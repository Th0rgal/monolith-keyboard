#include "hexagon_probe.h"

#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <iomanip>
#include <sstream>

namespace monolith {

namespace {

using RemoteHandle64 = uint64_t;
using RemoteHandle64OpenFn = int (*)(const char* name, RemoteHandle64* ph);
using RemoteHandle64CloseFn = int (*)(RemoteHandle64 h);
using RemoteSessionControlFn = int (*)(uint32_t req, void* data, uint32_t datalen);
using RpcmemAllocFn = void* (*)(int heapid, uint32_t flags, int size);
using RpcmemFreeFn = void (*)(void* po);

// Qualcomm FastRPC standard request ID for unsigned CDSP PD (`FASTRPC_UNSIGNED_MODULE` = 2, CDSP domain = 3)
constexpr uint32_t kFastRpcReqUnsignedModule = 2u;
constexpr int kCdspDomainId = 3;

struct FastRpcUnsignedPdReq {
    int domain;
    int enable;
};

std::string jsonEscape(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (c < 0x20) {
                    oss << "?";
                } else {
                    oss << static_cast<char>(c);
                }
                break;
        }
    }
    return oss.str();
}

}  // namespace

std::string HexagonProbeReceipt::toJson() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "{\n"
        << "  \"fastrpc_library_loaded\": " << (fastrpc_library_loaded ? "true" : "false") << ",\n"
        << "  \"symbols_resolved\": " << (symbols_resolved ? "true" : "false") << ",\n"
        << "  \"unsigned_pd_accepted\": " << (unsigned_pd_accepted ? "true" : "false") << ",\n"
        << "  \"skel_handle_opened\": " << (skel_handle_opened ? "true" : "false") << ",\n"
        << "  \"dsp_ready\": " << (dsp_ready ? "true" : "false") << ",\n"
        << "  \"last_rpc_rc\": " << last_rpc_rc << ",\n"
        << "  \"probe_us\": " << probe_us << ",\n"
        << "  \"stage\": \"" << jsonEscape(stage) << "\",\n"
        << "  \"detail\": \"" << jsonEscape(detail) << "\",\n"
        << "  \"active_backend\": \"" << jsonEscape(active_backend) << "\"\n"
        << "}";
    return oss.str();
}

HexagonProbeReceipt HexagonProbe::probe(HexagonFaultMode fault) {
    const auto t0 = std::chrono::steady_clock::now();
    HexagonProbeReceipt rec;
    rec.active_backend = "lean-infer-arm64-cpu";

    auto finish = [&](const char* stage, const std::string& detail) -> HexagonProbeReceipt {
        rec.stage = stage;
        rec.detail = detail;
        rec.probe_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
        return rec;
    };

    if (fault == HexagonFaultMode::ForceDlopenUnavailable) {
        return finish("dlopen_unavailable", "forced fault: libcdsprpc.so unavailable -> CPU fallback");
    }
    if (fault == HexagonFaultMode::ForceSymbolMissing) {
        rec.fastrpc_library_loaded = true;
        return finish("dlsym_incomplete", "forced fault: missing remote_handle64_open -> CPU fallback");
    }
    if (fault == HexagonFaultMode::ForceUnsignedPdRejected) {
        rec.fastrpc_library_loaded = true;
        rec.symbols_resolved = true;
        rec.last_rpc_rc = -14;
        return finish("unsigned_pd_rejected", "forced fault: unsigned CDSP PD rejected -> CPU fallback");
    }
    if (fault == HexagonFaultMode::ForceSkelOpenBlocked) {
        rec.fastrpc_library_loaded = true;
        rec.symbols_resolved = true;
        rec.unsigned_pd_accepted = true;
        rec.last_rpc_rc = -5;
        return finish("skel_open_blocked", "forced fault: CDSP skel open blocked -> CPU fallback");
    }

    (void)::dlerror();
    void* lib = ::dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        const char* err = ::dlerror();
        return finish(
            "dlopen_unavailable",
            std::string("libcdsprpc.so blocked or absent in current linker namespace: ") +
                (err ? err : "unknown dlerror"));
    }
    rec.fastrpc_library_loaded = true;

    auto closeLib = [&]() {
        if (lib) {
            ::dlclose(lib);
            lib = nullptr;
        }
    };

    if (fault == HexagonFaultMode::ForceSymbolMissing) {
        closeLib();
        return finish("dlsym_incomplete", "forced fault: missing remote_handle64_open -> CPU fallback");
    }

    auto fn_open = reinterpret_cast<RemoteHandle64OpenFn>(::dlsym(lib, "remote_handle64_open"));
    auto fn_close = reinterpret_cast<RemoteHandle64CloseFn>(::dlsym(lib, "remote_handle64_close"));
    auto fn_ctl = reinterpret_cast<RemoteSessionControlFn>(::dlsym(lib, "remote_session_control"));
    auto fn_alloc = reinterpret_cast<RpcmemAllocFn>(::dlsym(lib, "rpcmem_alloc"));
    auto fn_free = reinterpret_cast<RpcmemFreeFn>(::dlsym(lib, "rpcmem_free"));

    if (!fn_open || !fn_close || !fn_alloc || !fn_free) {
        closeLib();
        return finish("dlsym_incomplete", "FastRPC entrypoints incomplete in libcdsprpc.so -> CPU fallback");
    }
    rec.symbols_resolved = true;

    if (fault == HexagonFaultMode::ForceUnsignedPdRejected) {
        rec.last_rpc_rc = -14;
        closeLib();
        return finish("unsigned_pd_rejected", "forced fault: unsigned CDSP PD rejected -> CPU fallback");
    }

    if (fn_ctl) {
        FastRpcUnsignedPdReq req{kCdspDomainId, 1};
        int ctl_rc = fn_ctl(kFastRpcReqUnsignedModule, &req, sizeof(req));
        rec.last_rpc_rc = ctl_rc;
        if (ctl_rc != 0) {
            closeLib();
            return finish(
                "unsigned_pd_rejected",
                "remote_session_control(FASTRPC_UNSIGNED_MODULE, CDSP) returned rc=" +
                    std::to_string(ctl_rc) + " under ordinary app UID -> CPU fallback");
        }
        rec.unsigned_pd_accepted = true;
    }

    if (fault == HexagonFaultMode::ForceSkelOpenBlocked) {
        rec.last_rpc_rc = -5;
        closeLib();
        return finish("skel_open_blocked", "forced fault: CDSP skel open blocked -> CPU fallback");
    }

    // Attempt unprivileged synthetic projection Skel open on CDSP domain
    RemoteHandle64 handle = 0;
    const char* uri = "file:///liblinfer_hexagon_skel.so?linfer_hexagon_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    int open_rc = fn_open(uri, &handle);
    rec.last_rpc_rc = open_rc;
    if (open_rc != 0 || handle == 0) {
        closeLib();
        return finish(
            "skel_open_blocked",
            "remote_handle64_open(CDSP) returned rc=" + std::to_string(open_rc) +
                " (unprivileged app UID lacks signed/accessible CDSP skel or /dev/cdsprpc SELinux grant) -> CPU fallback");
    }

    rec.skel_handle_opened = true;
    rec.dsp_ready = true;
    (void)fn_close(handle);
    closeLib();
    return finish("dsp_ready", "FastRPC CDSP handle opened cleanly (CPU kept until >=20% p95/energy win verified)");
}

}  // namespace monolith
