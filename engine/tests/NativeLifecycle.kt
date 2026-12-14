package md.th0rgal.monolithkeyboard.engine

import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.FutureTask
import java.util.concurrent.TimeUnit

fun main(args: Array<String>) {
    val model = File(args[0])
    val invalid = File(args[1])
    val expectedProfile = 2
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
        check(engine.openLanguageModel(model))
        check(engine.modelLoaded && engine.modelPathLoaded == model.absolutePath)
        val loaded = NativeEngine.imeStatus()
        check("lean-infer" in loaded && "CPU" in loaded && "v$expectedProfile" in loaded && model.name !in loaded)

        // Verify C1 Kotlin contract methods: nextGeneration, scoreCandidates, nextLogits, reset, cancel, close
        val g1 = engine.nextGeneration()
        val scores = engine.scoreCandidates(
            "je trouve le clavier beaucoup plus ",
            listOf("agréable", "ageable", "agressif"),
            maxBudgetMs = 2000,
            generation = g1
        )
        check(scores.size == 3 && scores[0] > scores[2] && scores[2] > scores[1])
        val logits = engine.nextLogits(intArrayOf(1, 1411, 1443), maxBudgetMs = 2000)
        check(logits.size == 16384)
        val g2 = engine.nextGeneration()
        check(engine.scoreCandidates("je préfère ", listOf("clavier"), 2000, g1).isEmpty())
        engine.cancelLanguageModel(g2)
        check(engine.scoreCandidates("je préfère ", listOf("clavier"), 2000, g2).isEmpty())
        engine.resetLanguageModel()

        NativeEngine().destroy()
        check(NativeEngine.imeStatus() == loaded)
        check(!engine.reloadLanguageModel(invalid))
        check(!engine.modelLoaded && engine.modelPathLoaded == null && NativeEngine.imeStatus() != loaded)
        check(engine.reloadLanguageModel(model))
        check(!engine.reloadLanguageModel(File(invalid, "missing.linfer")))
        check(!engine.modelLoaded && engine.modelPathLoaded == null && "absent" in NativeEngine.imeStatus())
        check(engine.reloadLanguageModel(model))
        engine.closeLanguageModel()
        check(!engine.modelLoaded && engine.modelPathLoaded == null)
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
    println("Kotlin lifecycle passed: lean-infer tokenizer profile v$expectedProfile")
}
