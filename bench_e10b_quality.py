"""
Mini-Llama Inference Lab — E10b: Japanese Natural-Language Quality Verification
Specifically verifies the fastest configuration (E8_INT8_AllTriton = 719.2 tok/s)
against E3_FP16 and E4_Unfused_INT8 across 20 Japanese prompts x 64 greedy tokens!
"""
import copy
import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

from inference_engines import load_base_125m
from bench_e3_cudagraph import CUDAGraphDecoder
from bench_e7_triton_integration import TritonRMSNorm, TritonSwiGLU
from bench_e8_fused_int8_gemv import UnfusedInt8Linear, FusedInt8Linear, quantize_blocks

ROOT = Path(__file__).resolve().parent
TOKENIZER_JSON = Path(r"C:\Users\kohei\.gemini\antigravity\scratch\mini-llm\runs_125m_logs\tokenizer_ja_32k.json")

JP_PROMPTS = [
    "人工知能の発展によって、私たちの生活はどのように変化するでしょうか。",
    "日本の四季の中で、春には桜が咲き、多くの人々が花見を楽しみます。",
    "機械学習において、過学習を防ぐための代表的な手法としては",
    "強化学習とは、エージェントが環境と相互作用しながら報酬を最大化する",
    "東京は日本の首都であり、政治・経済・文化の中心地として",
    "深層学習モデルの推論を高速化するためには、量子化やカーネル融合が",
    "物理シミュレータと実世界の差異は、ロボット制御における大きな課題である。",
    "自然言語処理の分野では、Transformerアーキテクチャの登場により",
    "宇宙探査の歴史を振り返ると、アポロ計画による月面着陸は",
    "健康的な生活を維持するためには、バランスの良い食事と適度な運動が",
    "プログラミング言語Pythonは、簡潔な文法と豊富なライブラリにより",
    "再生可能エネルギーの普及は、地球温暖化対策において極めて重要であり",
    "歴史上、多くの科学的発見は偶然の観察と粘り強い検証から生まれた。",
    "量子コンピュータは、従来のコンピュータでは解くことが困難な問題を",
    "日本の伝統文化には、茶道や華道、歌舞伎など多様な芸術が存在する。",
    "統計学における仮説検定では、帰無仮説と対立仮説を設定し",
    "自動運転技術の実用化に向けて、センサー融合と安全性検証が進められている。",
    "GPUの並列計算能力を活用することで、大規模な行列積を高速に処理できる。",
    "データサイエンスの現場では、データの前処理と品質確認が成果を左右する。",
    "未来のロボットは、人間と協調しながら複雑な作業をこなすことが期待される。",
]


def main():
    device = torch.device("cuda")
    tok = Tokenizer.from_file(str(TOKENIZER_JSON))

    base = load_base_125m(device="cuda", dtype=torch.float16)
    e4 = quantize_blocks(base, UnfusedInt8Linear)
    e8_all = quantize_blocks(base, FusedInt8Linear)
    for blk in e8_all.blocks:
        blk.norm1 = TritonRMSNorm(blk.norm1)
        blk.norm2 = TritonRMSNorm(blk.norm2)
        blk.ffn = TritonSwiGLU(blk.ffn)
    e8_all.norm_f = TritonRMSNorm(e8_all.norm_f)

    dec_fp16 = CUDAGraphDecoder(base, batch_size=1, max_seq_len=160, device=device, dtype=torch.float16)
    dec_e4 = CUDAGraphDecoder(e4, batch_size=1, max_seq_len=160, device=device, dtype=torch.float16)
    dec_e8_all = CUDAGraphDecoder(e8_all, batch_size=1, max_seq_len=160, device=device, dtype=torch.float16)

    exact_vs_e4, exact_vs_fp16 = 0, 0
    tok_match_e4, tok_match_fp16, total_toks = 0, 0, 0
    gen_len = 64

    for p_text in JP_PROMPTS:
        ids = tok.encode(p_text).ids
        p = torch.tensor([ids], device=device, dtype=torch.long)
        T0 = p.shape[1]
        o_fp16, _ = dec_fp16.generate_timed(p, max_new_tokens=gen_len)
        o_e4, _ = dec_e4.generate_timed(p, max_new_tokens=gen_len)
        o_e8, _ = dec_e8_all.generate_timed(p, max_new_tokens=gen_len)

        g_fp16, g_e4, g_e8 = o_fp16[0, T0:], o_e4[0, T0:], o_e8[0, T0:]
        if torch.equal(g_e8, g_e4):
            exact_vs_e4 += 1
        if torch.equal(g_e8, g_fp16):
            exact_vs_fp16 += 1
        tok_match_e4 += int((g_e8 == g_e4).sum().item())
        tok_match_fp16 += int((g_e8 == g_fp16).sum().item())
        total_toks += gen_len

    res = {
        "n_prompts": len(JP_PROMPTS),
        "gen_len": gen_len,
        "total_tokens": total_toks,
        "e8_alltriton_vs_e4_exact_seq_pct": round(100.0 * exact_vs_e4 / len(JP_PROMPTS), 1),
        "e8_alltriton_vs_e4_token_match_pct": round(100.0 * tok_match_e4 / total_toks, 2),
        "e8_alltriton_vs_fp16_exact_seq_pct": round(100.0 * exact_vs_fp16 / len(JP_PROMPTS), 1),
        "e8_alltriton_vs_fp16_token_match_pct": round(100.0 * tok_match_fp16 / total_toks, 2),
    }
    print("=== E10b: Japanese Natural-Language Quality Check (E8_INT8_AllTriton, 20 prompts x 64 tokens) ===")
    for k, v in res.items():
        print(f"  {k}: {v}")
    out_path = ROOT / "results_e10b_quality.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
