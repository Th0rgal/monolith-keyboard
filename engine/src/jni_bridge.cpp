#include <jni.h>
#include <unicode/ustring.h>
#include <unicode/utf16.h>

#include <memory>
#include <string>
#include <vector>

#include "autocorrect_engine.h"

namespace {

using monolith::AutocorrectEngine;
using monolith::TouchPoint;

enum class InputKind { Exact, LeftContext };

std::string jstrToStd(JNIEnv* env, jstring s, InputKind kind = InputKind::Exact) {
    if (!s) return {};
    const jsize length = env->GetStringLength(s);
    if (length == 0 || length > INT32_MAX / 3) return {};
    const jchar* chars = env->GetStringChars(s, nullptr);
    if (!chars) return {};
    const int32_t skip = kind == InputKind::LeftContext && U16_IS_TRAIL(chars[0]) ? 1 : 0;
    std::vector<UChar> source(chars + skip, chars + length);
    env->ReleaseStringChars(s, chars);
    if (source.empty()) return {};
    UErrorCode status = U_ZERO_ERROR;
    int32_t bytes = 0;
    std::string out(length * 3, '\0');
    u_strToUTF8(out.data(), out.size(), &bytes, source.data(), length - skip, &status);
    if (U_FAILURE(status)) return {};
    out.resize(bytes);
    return out;
}

jstring toJavaString(JNIEnv* env, const std::string& text) {
    if (text.empty() || text.size() > INT32_MAX) return env->NewStringUTF("");
    std::vector<UChar> decoded(text.size());
    UErrorCode status = U_ZERO_ERROR;
    int32_t length = 0;
    u_strFromUTF8(decoded.data(), decoded.size(), &length, text.data(), text.size(), &status);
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

JNIEXPORT jboolean JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeLoadModel(
    JNIEnv* env, jobject, jlong ptr, jstring gguf_path, jint threads) {
    auto* eng = reinterpret_cast<AutocorrectEngine*>(ptr);
    if (!eng) return JNI_FALSE;
    return eng->loadLanguageModel(jstrToStd(env, gguf_path), static_cast<int>(threads)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_md_th0rgal_monolithkeyboard_engine_NativeEngine_nativeTokenizerProfile(JNIEnv*, jobject, jlong ptr) {
    auto* engine = reinterpret_cast<AutocorrectEngine*>(ptr);
    return engine ? engine->tokenizerProfile() : 0;
}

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
    const auto typed = jstrToStd(env, raw);
    if (typed.empty() && raw && env->GetStringLength(raw) > 0) return toJStringArray(env, {});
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
