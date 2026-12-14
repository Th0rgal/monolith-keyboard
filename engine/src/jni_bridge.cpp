#include <jni.h>
#include <unicode/ustring.h>
#include <unicode/utf16.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "autocorrect_engine.h"

namespace {

using monolith::AutocorrectEngine;
using monolith::ScoreOutcome;
using monolith::TouchPoint;

enum class InputKind { Exact, LeftContext };

std::string jstrToStd(JNIEnv* env, jstring s, InputKind kind = InputKind::Exact, bool* ok_out = nullptr) {
    if (ok_out) *ok_out = true;
    if (!s) return {};
    const jsize length = env->GetStringLength(s);
    if (length == 0) return {};
    if (length > INT32_MAX / 3) {
        if (ok_out) *ok_out = false;
        return {};
    }
    const jchar* chars = env->GetStringChars(s, nullptr);
    if (!chars) {
        if (ok_out) *ok_out = false;
        return {};
    }
    const int32_t skip = kind == InputKind::LeftContext && U16_IS_TRAIL(chars[0]) ? 1 : 0;
    std::vector<UChar> source(chars + skip, chars + length);
    env->ReleaseStringChars(s, chars);
    if (source.empty()) return {};
    UErrorCode status = U_ZERO_ERROR;
    int32_t bytes = 0;
    std::string out(static_cast<size_t>(length) * 3, '\0');
    u_strToUTF8(out.data(), static_cast<int32_t>(out.size()), &bytes, source.data(), length - skip, &status);
    if (U_FAILURE(status)) {
        if (ok_out) *ok_out = false;
        return {};
    }
    out.resize(static_cast<size_t>(bytes));
    return out;
}

jstring toJavaString(JNIEnv* env, const std::string& text) {
    if (text.empty() || text.size() > INT32_MAX) return env->NewStringUTF("");
    std::vector<UChar> decoded(text.size());
    UErrorCode status = U_ZERO_ERROR;
    int32_t length = 0;
    u_strFromUTF8(decoded.data(), static_cast<int32_t>(decoded.size()), &length,
                  text.data(), static_cast<int32_t>(text.size()), &status);
    if (U_FAILURE(status)) return env->NewStringUTF("");
    std::vector<jchar> units(decoded.begin(), decoded.begin() + length);
    return env->NewString(units.data(), length);
}

std::vector<TouchPoint> unpackTouches(JNIEnv* env, jfloatArray xs, jfloatArray ys, jbyteArray keys) {
    std::vector<TouchPoint> out;
    if (!xs || !ys || !keys) return out;
    jsize n = env->GetArrayLength(xs);
    if (n <= 0 || env->GetArrayLength(ys) != n || env->GetArrayLength(keys) != n) return out;
    jfloat* px = env->GetFloatArrayElements(xs, nullptr);
    jfloat* py = env->GetFloatArrayElements(ys, nullptr);
    jbyte* pk = env->GetByteArrayElements(keys, nullptr);
    out.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        TouchPoint pt;
        pt.x = px[i];
        pt.y = py[i];
        pt.key = static_cast<char>(pk[i]);
        out.push_back(pt);
    }
    env->ReleaseFloatArrayElements(xs, px, JNI_ABORT);
    env->ReleaseFloatArrayElements(ys, py, JNI_ABORT);
    env->ReleaseByteArrayElements(keys, pk, JNI_ABORT);
    return out;
}

std::vector<int32_t> unpackIntArray(JNIEnv* env, jintArray arr) {
    std::vector<int32_t> out;
    if (!arr) return out;
    const jsize n = env->GetArrayLength(arr);
    if (n <= 0) return out;
    out.resize(static_cast<size_t>(n));
    env->GetIntArrayRegion(arr, 0, n, reinterpret_cast<jint*>(out.data()));
    return out;
}

jfloatArray toJFloatArray(JNIEnv* env, const std::vector<float>& vals) {
    jfloatArray arr = env->NewFloatArray(static_cast<jsize>(vals.size()));
    if (arr && !vals.empty()) {
        env->SetFloatArrayRegion(arr, 0, static_cast<jsize>(vals.size()), vals.data());
    }
    return arr;
}

jobjectArray toJStringArray(JNIEnv* env, const std::vector<std::string>& items) {
    jclass str_cls = env->FindClass("java/lang/String");
    jobjectArray arr = env->NewObjectArray(static_cast<jsize>(items.size()), str_cls, nullptr);
    for (size_t i = 0; i < items.size(); ++i) {
        jstring js = toJavaString(env, items[i]);
        env->SetObjectArrayElement(arr, static_cast<jsize>(i), js);
        env->DeleteLocalRef(js);
    }
    env->DeleteLocalRef(str_cls);
    return arr;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeCreate(JNIEnv*, jobject) {
    return reinterpret_cast<jlong>(new AutocorrectEngine());
}

JNIEXPORT void JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeDestroy(JNIEnv*, jobject, jlong ptr) {
    delete reinterpret_cast<AutocorrectEngine*>(ptr);
}

JNIEXPORT jboolean JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeLoadLexicon(
    JNIEnv* env, jobject, jlong ptr, jstring path) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return JNI_FALSE;
    return eng->loadLexicon(jstrToStd(env, path)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeLoadPersonalDict(
    JNIEnv* env, jobject, jlong ptr, jstring path) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return 0;
    return static_cast<jint>(eng->loadPersonalDictionary(jstrToStd(env, path)));
}

JNIEXPORT jint JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeLoadShortcuts(
    JNIEnv* env, jobject, jlong ptr, jstring path) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return 0;
    return static_cast<jint>(eng->loadShortcuts(jstrToStd(env, path)));
}

JNIEXPORT void JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeSetSubtlety(
    JNIEnv*, jobject, jlong ptr, jint preset) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return;
    auto p = static_cast<monolith::SubtletyPreset>(preset < 0 ? 0 : (preset > 2 ? 2 : preset));
    eng->setSubtletyPreset(p);
}

// --- C1 lean-infer in-process JNI contract: open, reset, scoreCandidates, nextLogits, cancel, close ---

JNIEXPORT jboolean JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeOpenModel(
    JNIEnv* env, jobject, jlong ptr, jstring linfer_path, jstring tokenizer_path, jint threads, jint max_ctx) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return JNI_FALSE;
    return eng->openLanguageModel(
        jstrToStd(env, linfer_path),
        jstrToStd(env, tokenizer_path),
        static_cast<int>(threads),
        static_cast<int>(max_ctx)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeLoadModel(
    JNIEnv* env, jobject, jlong ptr, jstring linfer_path, jint threads) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return JNI_FALSE;
    return eng->loadLanguageModel(jstrToStd(env, linfer_path), static_cast<int>(threads)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeResetModel(
    JNIEnv*, jobject, jlong ptr) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (eng) eng->resetLanguageModel();
}

JNIEXPORT void JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeCancelModel(
    JNIEnv*, jobject, jlong ptr, jlong generation) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (eng) eng->cancelLanguageModel(generation > 0 ? static_cast<uint64_t>(generation) : 0ULL);
}

JNIEXPORT void JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeCloseModel(
    JNIEnv*, jobject, jlong ptr) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (eng) eng->closeLanguageModel();
}

JNIEXPORT jlong JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeNextGeneration(
    JNIEnv*, jobject, jlong ptr) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    return eng ? static_cast<jlong>(eng->nextLanguageModelGeneration()) : 0L;
}

JNIEXPORT jint JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeTokenizerProfile(JNIEnv*, jobject, jlong ptr) {
    auto* engine = reinterpret_cast<AutocorrectEngine*>(ptr);
    return engine ? engine->tokenizerProfile() : 0;
}

JNIEXPORT jstring JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeModelStatus(
    JNIEnv* env, jobject, jlong ptr) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return toJavaString(env, "lean-infer · unavailable");
    return toJavaString(env, eng->languageModelStatus());
}

JNIEXPORT jstring JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeModelError(
    JNIEnv* env, jobject, jlong ptr) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return toJavaString(env, "null engine");
    return toJavaString(env, eng->languageModelError());
}

JNIEXPORT jfloatArray JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeScoreCandidates(
    JNIEnv* env, jobject, jlong ptr, jstring ctx, jobjectArray candidates, jint budget_ms, jlong generation) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng || !candidates) return toJFloatArray(env, {});
    const jsize n = env->GetArrayLength(candidates);
    if (n <= 0) return toJFloatArray(env, {});
    bool ctx_ok = true;
    const std::string context = jstrToStd(env, ctx, InputKind::LeftContext, &ctx_ok);
    if (!ctx_ok) return toJFloatArray(env, {});

    std::vector<std::string> cands;
    cands.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        auto js = static_cast<jstring>(env->GetObjectArrayElement(candidates, i));
        bool ok = true;
        std::string w = jstrToStd(env, js, InputKind::Exact, &ok);
        if (js) env->DeleteLocalRef(js);
        if (!ok || w.empty()) return toJFloatArray(env, {});
        cands.push_back(std::move(w));
    }
    ScoreOutcome out = ScoreOutcome::Skipped;
    auto scores = eng->scoreCandidates(
        context, cands, static_cast<int>(budget_ms), &out,
        generation > 0 ? static_cast<uint64_t>(generation) : 0ULL);
    if (out != ScoreOutcome::Complete || scores.size() != cands.size()) {
        return toJFloatArray(env, {});
    }
    return toJFloatArray(env, scores);
}

JNIEXPORT jfloatArray JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeScoreBranches(
    JNIEnv* env, jobject, jlong ptr, jintArray ctx_ids, jintArray flat_suffix_ids,
    jintArray suffix_lengths, jint budget_ms, jlong generation) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng || !ctx_ids || !flat_suffix_ids || !suffix_lengths) return toJFloatArray(env, {});
    auto prefix = unpackIntArray(env, ctx_ids);
    auto flat = unpackIntArray(env, flat_suffix_ids);
    auto lens = unpackIntArray(env, suffix_lengths);
    if (prefix.empty() || lens.empty()) return toJFloatArray(env, {});

    std::vector<std::vector<int32_t>> branches;
    branches.reserve(lens.size());
    size_t cursor = 0;
    for (int32_t len : lens) {
        if (len <= 0 || cursor + static_cast<size_t>(len) > flat.size()) return toJFloatArray(env, {});
        branches.emplace_back(flat.begin() + static_cast<ptrdiff_t>(cursor),
                              flat.begin() + static_cast<ptrdiff_t>(cursor + static_cast<size_t>(len)));
        cursor += static_cast<size_t>(len);
    }
    if (cursor != flat.size()) return toJFloatArray(env, {});

    ScoreOutcome out = ScoreOutcome::Skipped;
    auto scores = eng->scoreCandidateBranches(
        prefix, branches, static_cast<int>(budget_ms), &out,
        generation > 0 ? static_cast<uint64_t>(generation) : 0ULL);
    if (out != ScoreOutcome::Complete || scores.size() != branches.size()) {
        return toJFloatArray(env, {});
    }
    return toJFloatArray(env, scores);
}

JNIEXPORT jfloatArray JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeNextLogits(
    JNIEnv* env, jobject, jlong ptr, jintArray ctx_ids, jint budget_ms, jlong generation) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng || !ctx_ids) return toJFloatArray(env, {});
    auto prefix = unpackIntArray(env, ctx_ids);
    if (prefix.empty()) return toJFloatArray(env, {});
    ScoreOutcome out = ScoreOutcome::Skipped;
    auto logits = eng->nextLogits(
        prefix, static_cast<int>(budget_ms), &out,
        generation > 0 ? static_cast<uint64_t>(generation) : 0ULL);
    if (out != ScoreOutcome::Complete) return toJFloatArray(env, {});
    return toJFloatArray(env, logits);
}

// --- Spatial calibration & IME text decision JNI entrypoints ---

JNIEXPORT jboolean JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeLoadCalibration(
    JNIEnv* env, jobject, jlong ptr, jint display_id, jstring json) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return JNI_FALSE;
    return eng->loadSpatialCalibration(static_cast<int>(display_id), jstrToStd(env, json)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeExportCalibration(
    JNIEnv* env, jobject, jlong ptr, jint display_id) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return env->NewStringUTF("{}");
    return env->NewStringUTF(eng->exportSpatialCalibration(static_cast<int>(display_id)).c_str());
}

JNIEXPORT jboolean JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeLoadRankerWeights(
    JNIEnv* env, jobject, jlong ptr, jstring json) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return JNI_FALSE;
    return eng->loadRankerWeights(jstrToStd(env, json)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeExportRankerWeights(
    JNIEnv* env, jobject, jlong ptr) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return env->NewStringUTF("{}");
    return env->NewStringUTF(eng->exportRankerWeights().c_str());
}

JNIEXPORT jobjectArray JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeSuggestWhileTyping(
    JNIEnv* env, jobject, jlong ptr, jint display_id, jstring raw,
    jfloatArray xs, jfloatArray ys, jbyteArray keys, jstring ctx) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return toJStringArray(env, {});
    auto touches = unpackTouches(env, xs, ys, keys);
    auto suggs = eng->suggestWhileTyping(
        static_cast<int>(display_id), jstrToStd(env, raw), touches, jstrToStd(env, ctx, InputKind::LeftContext));
    return toJStringArray(env, suggs);
}

// Returns packed String[]: [0]=commit_text, [1]=was_autocorrected("1"/"0"), [2]=is_accent("1"/"0"),
// [3]=confidence_str, [4..]=suggestions
JNIEXPORT jobjectArray JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeDecideOnCommit(
    JNIEnv* env, jobject, jlong ptr, jint display_id, jstring raw,
    jfloatArray xs, jfloatArray ys, jbyteArray keys, jstring ctx) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return toJStringArray(env, {});
    auto touches = unpackTouches(env, xs, ys, keys);
    bool raw_ok = true;
    const auto typed = jstrToStd(env, raw, InputKind::Exact, &raw_ok);
    if (!raw_ok || (typed.empty() && raw && env->GetStringLength(raw) > 0)) return toJStringArray(env, {});
    auto dec = eng->decideOnCommit(static_cast<int>(display_id), typed, touches, jstrToStd(env, ctx, InputKind::LeftContext));
    std::vector<std::string> packed;
    packed.push_back(dec.commit_text);
    packed.push_back(dec.was_autocorrected ? "1" : "0");
    packed.push_back(dec.is_accent_only ? "1" : "0");
    packed.push_back(std::to_string(dec.confidence));
    for (const auto& s : dec.suggestions) packed.push_back(s);
    return toJStringArray(env, packed);
}

JNIEXPORT jobjectArray JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativePredictNextWords(
    JNIEnv* env, jobject, jlong ptr, jstring ctx, jint top_k) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return toJStringArray(env, {});
    return toJStringArray(env, eng->predictNextWords(jstrToStd(env, ctx, InputKind::LeftContext), static_cast<int>(top_k)));
}

JNIEXPORT void JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeRecordAccepted(
    JNIEnv* env, jobject, jlong ptr, jint display_id, jstring word,
    jfloatArray xs, jfloatArray ys, jbyteArray keys) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return;
    auto touches = unpackTouches(env, xs, ys, keys);
    eng->recordAcceptedWord(static_cast<int>(display_id), jstrToStd(env, word), touches);
}

JNIEXPORT void JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeRecordReverted(
    JNIEnv* env, jobject, jlong ptr, jstring raw, jstring rejected) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return;
    eng->recordRevertedCorrection(jstrToStd(env, raw), jstrToStd(env, rejected));
}

JNIEXPORT jboolean JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeIsValidWord(
    JNIEnv* env, jobject, jlong ptr, jstring word) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return JNI_FALSE;
    return eng->isValidWord(jstrToStd(env, word)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeAddPersonalWord(
    JNIEnv* env, jobject, jlong ptr, jstring word) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return;
    eng->addPersonalWord(jstrToStd(env, word));
}

}  // extern "C"
