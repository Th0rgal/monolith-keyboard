package md.th0rgal.monolithkeyboard.engine

import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.FutureTask
import java.util.concurrent.TimeUnit

fun main(args: Array<String>) {
    val model = File(args[0])
    val invalid = File(args[1])
    val expectedProfile = if (model.name.contains("34m-v2")) 2 else 1
    val initial = NativeEngine.imeStatus()
    val engine = NativeEngine(ime = true)
    val entered = CountDownLatch(1)
    val resume = CountDownLatch(1)
    val touches = object : AbstractList<TouchSample>() {
        override val size = 1
        override fun get(index: Int): TouchSample {
            entered.countDown()
            check(resume.await(10, TimeUnit.SECONDS))
            return TouchSample(0.5f, 0.5f, 'a')
        }
    }
    try {
        check(engine.reloadLanguageModel(model))
        check(engine.modelLoaded && engine.modelPathLoaded == model.absolutePath)
        val loaded = NativeEngine.imeStatus()
        check("CPU" in loaded && "v$expectedProfile" in loaded && model.name !in loaded)
        NativeEngine().destroy()
        check(NativeEngine.imeStatus() == loaded)
        check(!engine.reloadLanguageModel(invalid))
        check(!engine.modelLoaded && engine.modelPathLoaded == null && NativeEngine.imeStatus() != loaded)
        check(engine.reloadLanguageModel(model))
        check(!engine.reloadLanguageModel(File(invalid, "missing.gguf")))
        check(!engine.modelLoaded && engine.modelPathLoaded == null && "absent" in NativeEngine.imeStatus())
        check(engine.reloadLanguageModel(model))
        val active = FutureTask { engine.recordAccepted(0, "a", touches) }
        Thread(active).start()
        check(entered.await(10, TimeUnit.SECONDS))
        val raw = "cafe\u0301"
        val decision = engine.decideOnCommit(0, raw, emptyList(), "je veux un ")
        check(!decision.wasAutocorrected && decision.commitText == raw && decision.rawText == raw)
        check(engine.predictNextWords("je préfère ").isEmpty())
        engine.destroy()
        check(!engine.modelLoaded && engine.modelPathLoaded == null)
        check(NativeEngine.imeStatus() == initial)
        val replacement = NativeEngine(ime = true)
        try {
            check(replacement.reloadLanguageModel(model))
            resume.countDown()
            active.get(10, TimeUnit.SECONDS)
            engine.destroy()
            check(!engine.modelLoaded && engine.modelPathLoaded == null && !engine.reloadLanguageModel(model))
            check(NativeEngine.imeStatus() == loaded)
        } finally {
            replacement.destroy()
        }
    } finally {
        resume.countDown()
        engine.destroy()
    }
    check(NativeEngine.imeStatus() == initial)
    println("Kotlin lifecycle passed: tokenizer profile v$expectedProfile")
}
