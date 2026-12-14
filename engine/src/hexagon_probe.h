#pragma once

#include <cstdint>
#include <string>

namespace monolith {

enum class HexagonFaultMode : int {
    None = 0,
    ForceDlopenUnavailable = 1,
    ForceSymbolMissing = 2,
    ForceUnsignedPdRejected = 3,
    ForceSkelOpenBlocked = 4,
};

struct HexagonProbeReceipt {
    bool fastrpc_library_loaded = false;
    bool symbols_resolved = false;
    bool unsigned_pd_accepted = false;
    bool skel_handle_opened = false;
    bool dsp_ready = false;
    int last_rpc_rc = -1;
    double probe_us = 0.0;
    std::string stage;           // e.g. "dlopen_unavailable", "unsigned_pd_rejected", "skel_open_blocked", "dsp_ready"
    std::string detail;
    std::string active_backend;  // "lean-infer-arm64-cpu" unless dsp_ready && parity+speedup verified

    std::string toJson() const;
};

class HexagonProbe {
public:
    // Probes unprivileged in-process Hexagon CDSP FastRPC availability under the current UID.
    // Never invokes su/root, shell commands, or external daemons; always closes handles cleanly.
    static HexagonProbeReceipt probe(HexagonFaultMode fault = HexagonFaultMode::None);
};

}  // namespace monolith
