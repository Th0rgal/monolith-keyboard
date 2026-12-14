import LeanInfer.IR.BlockGraph
import LeanInfer.Targets.TargetProfile
import LeanInfer.Planner.VaBanks
import LeanInfer.Pack.LinferFormat
import LeanInfer.Packer.Packer

/-!
# `MonolithLlama` — Declarative `lean-infer` Model Plugin for Monolith Bilingual FR/EN LM

Pinned against `Th0rgal/lean-infer` @ `7ff756ed72b0788fbdba0c1bf02309bdbe13c480` without mutating
`lean-infer`.

Specifies:
- 8-layer (`monolith_fr_en_34m_v2`, `33,563,136` parameters) and 6-layer (`monolith_fr_en_27m_6l`,
  `27,269,632` parameters) dense Llama decoder architectures:
  * `vocabSize = 16384`, `hiddenDim = 512`, tied `model.embed_tokens.weight` `[16384, 512]`
  * GQA causal attention: `8` Q heads, `4` KV heads, `headDim = 64`, half-split RoPE (`theta = 10000`)
  * Dense SwiGLU MLP: `intermDim = 1536` (`gate_proj`, `up_proj` `[1536, 512]`, `down_proj` `[512, 1536]`)
  * Standard RMSNorm (`offsetOneRmsNorm = false`, `rms_norm_eps = 1e-5`) staged as `[1, 512]` F32
- Kernel-checked architecture validity, exact parameter counts, exact `F32` / `HQ8` (`hq8Tile`)
  payload byte totals, and `LinferManifestSound` admission on both `arm64HostRef` and
  `sm8750HexagonV79` (`Motorola Razr 60 Ultra`).
-/

namespace Monolith.LeanInferPlugin

open LeanInfer.IR
open LeanInfer.Targets
open LeanInfer.Planner
open LeanInfer.Pack
open LeanInfer.Packer

def monolithVocabSize : Nat := 16384
def monolithHiddenDim : Nat := 512
def monolithNumQHeads : Nat := 8
def monolithNumKvHeads : Nat := 4
def monolithHeadDim : Nat := 64
def monolithIntermDim : Nat := 1536
def monolithMaxContext : Nat := 256

def buildMonolithLayers (projFmt : QuantFormat) : Nat → Nat → List LayerBlock
  | _, 0 => []
  | idx, rem + 1 =>
    { layerIdx         := idx
      hiddenDim        := monolithHiddenDim
      residualStreams  := 1
      hcLowRank        := 0
      offsetOneRmsNorm := false
      rmsEpsMicro      := 10
      seqMix           := .denseCausalAttn monolithNumQHeads monolithNumKvHeads monolithHeadDim projFmt
      chanMix          := .denseSwiGlu monolithHiddenDim monolithIntermDim projFmt
      hasEngram        := false } :: buildMonolithLayers projFmt (idx + 1) rem

/-- Monolith v2 8-layer dense bilingual FR/EN Llama (`33,563,136` parameters, tied embeddings). -/
def monolithArchSpec (numLayers : Nat) (matrixFmt : QuantFormat) : ModelArchSpec := {
  name             := s!"monolith-fr-en-{numLayers}l"
  vocabSize        := monolithVocabSize
  hiddenDim        := monolithHiddenDim
  residualStreams  := 1
  hcLowRank        := 0
  offsetOneRmsNorm := false
  maxContext       := monolithMaxContext
  embedQuant       := matrixFmt
  lmHeadQuant      := matrixFmt
  layers           := buildMonolithLayers matrixFmt 0 numLayers
  engram?          := none
  mtp?             := none
}

def monolith_fr_en_34m_v2_hq8 : ModelArchSpec := monolithArchSpec 8 .hq8Tile
def monolith_fr_en_34m_v2_f32 : ModelArchSpec := monolithArchSpec 8 .f32
def monolith_fr_en_27m_6l_hq8 : ModelArchSpec := monolithArchSpec 6 .hq8Tile

/-- Exact unique parameter count with tied `embed_tokens` / `lm_head` and `[1, 512]` RMSNorms. -/
def monolithParamElements (numLayers : Nat) : Nat :=
  let h := monolithHiddenDim
  let kv := monolithNumKvHeads * monolithHeadDim
  let f := monolithIntermDim
  let embed := monolithVocabSize * h
  let perLayer := (h * h) + 2 * (kv * h) + (h * h) + 3 * (f * h) + 2 * h
  let finalNorm := h
  embed + numLayers * perLayer + finalNorm

/-- Exact 74-tensor (for 8L) or 56-tensor (for 6L) `.linfer` layout entries matching `stage_linfer_v2.py`. -/
def monolithLayoutEntries (numLayers : Nat) (matrixFmt : QuantFormat) : List PackLayoutEntry :=
  let h := monolithHiddenDim
  let kv := monolithNumKvHeads * monolithHeadDim
  let f := monolithIntermDim
  let embed : PackLayoutEntry := {
    name := "model.embed_tokens.weight", layerIdx := 0,
    fmt := matrixFmt, hadBlock := 0, rows := monolithVocabSize, cols := h
  }
  let layerEntries := (List.range numLayers).flatMap fun i =>
    let p := s!"model.layers.{i}."
    [ { name := p ++ "self_attn.q_proj.weight", layerIdx := i, fmt := matrixFmt, hadBlock := 0, rows := h, cols := h },
      { name := p ++ "self_attn.k_proj.weight", layerIdx := i, fmt := matrixFmt, hadBlock := 0, rows := kv, cols := h },
      { name := p ++ "self_attn.v_proj.weight", layerIdx := i, fmt := matrixFmt, hadBlock := 0, rows := kv, cols := h },
      { name := p ++ "self_attn.o_proj.weight", layerIdx := i, fmt := matrixFmt, hadBlock := 0, rows := h, cols := h },
      { name := p ++ "mlp.gate_proj.weight", layerIdx := i, fmt := matrixFmt, hadBlock := 0, rows := f, cols := h },
      { name := p ++ "mlp.up_proj.weight", layerIdx := i, fmt := matrixFmt, hadBlock := 0, rows := f, cols := h },
      { name := p ++ "mlp.down_proj.weight", layerIdx := i, fmt := matrixFmt, hadBlock := 0, rows := h, cols := f },
      { name := p ++ "input_layernorm.weight", layerIdx := i, fmt := .f32, hadBlock := 0, rows := 1, cols := h },
      { name := p ++ "post_attention_layernorm.weight", layerIdx := i, fmt := .f32, hadBlock := 0, rows := 1, cols := h } ]
  let finalNorm : PackLayoutEntry := {
    name := "model.norm.weight", layerIdx := numLayers - 1,
    fmt := .f32, hadBlock := 0, rows := 1, cols := h
  }
  (embed :: layerEntries) ++ [finalNorm]

/-- Sum of `.linfer` tiled payload bytes across all tensors in `monolithLayoutEntries`. -/
def monolithPayloadBytes (matrixFmt : QuantFormat) (numLayers : Nat) : Nat :=
  (monolithLayoutEntries numLayers matrixFmt).foldl
    (fun acc e => acc + e.fmt.tiledBytes e.rows e.cols) 0

theorem monolith_v2_hq8_arch_valid : monolith_fr_en_34m_v2_hq8.isValid = true := by decide
theorem monolith_v2_f32_arch_valid : monolith_fr_en_34m_v2_f32.isValid = true := by decide
theorem monolith_6l_hq8_arch_valid : monolith_fr_en_27m_6l_hq8.isValid = true := by decide

theorem monolith_v2_tensor_count : (monolithLayoutEntries 8 .hq8Tile).length = 74 := by decide
theorem monolith_6l_tensor_count : (monolithLayoutEntries 6 .hq8Tile).length = 56 := by decide

theorem monolith_v2_param_count : monolithParamElements 8 = 33563136 := by decide
theorem monolith_6l_param_count : monolithParamElements 6 = 27269632 := by decide

theorem monolith_v2_f32_payload_bytes : monolithPayloadBytes .f32 8 = 134252544 := by decide
theorem monolith_v2_hq8_payload_bytes : monolithPayloadBytes .hq8Tile 8 = 34637824 := by decide

theorem monolith_v2_all_entries_valid_hq8 :
    (monolithLayoutEntries 8 .hq8Tile).all layoutEntryOk = true := by decide

theorem monolith_v2_all_entries_valid_f32 :
    (monolithLayoutEntries 8 .f32).all layoutEntryOk = true := by decide

/-- Verify that a packed `.linfer` file satisfies `LinferManifestSound` on both `arm64HostRef`
    and `sm8750HexagonV79`, passes all payload CRC-32 checks, and matches the exact Monolith
    tensor table (`rows`, `cols`, `fmt`, `hadBlock = 0`). -/
def verifyMonolithContainer (path : String) (numLayers : Nat) (matrixFmt : QuantFormat) : IO Bool := do
  let buf ← IO.FS.readBinFile path
  let expected := monolithLayoutEntries numLayers matrixFmt
  match decodeAndValidateLinferDirectory? TargetProfile.sm8750HexagonV79 buf,
        decodeAndValidateLinferDirectory? TargetProfile.arm64HostRef buf with
  | some mHex, some mArm =>
    let crcOk := verifyLinferPayloadsBool mHex buf && verifyLinferPayloadsBool mArm buf
    let countOk := mHex.tensors.length == expected.length
    let schemaOk := expected.all fun e =>
      match mHex.tensors.find? (fun t => t.name == e.name) with
      | none => false
      | some t =>
        t.layerIdx == e.layerIdx &&
        t.fmt == e.fmt &&
        t.hadBlock == 0 &&
        t.rows == e.rows &&
        t.cols == e.cols &&
        t.byteLen == e.fmt.tiledBytes e.rows e.cols
    return crcOk && countOk && schemaOk
  | _, _ =>
    return false

end Monolith.LeanInferPlugin
