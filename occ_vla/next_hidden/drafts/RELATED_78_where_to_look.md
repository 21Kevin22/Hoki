# (78) 先行研究メモ：閉じた入れ物のどこを探すか（2026-12-17, 3 つの調査エージェントが本文を読んだ結果の要約. 数字は本文で確かめたもの）

## 仕組みの型
1. 入れ物ごとに別々に点数を付ける（選択式にしない）：Paudel+ 2603.23800（入れ物ごとに P(中にある) を LLM に聞き, 正規化しない. llm-direct より良い. gpt-5 の費用 242 vs 275, Llama3.2-3B 281 vs 806）, Housekeep 2205.10712（zero-shot MLM の mAP 0.42 は random 0.46 と同程度）, ESC 2301.13166, Knowing Where to Look 2611.00499（VLM の p を log-odds に足す. 14/16 vs 8/16 vs 7/16. 同じ質問 10 回で同じ点数は 54%）.
2. 弱い事前分布 + 空を開けたら更新 + 開ける費用：COMBS 2611.15964（Eq.11 の負の更新, 期待発見/費用で順番）, LLM-MCTS 2305.14078（LLM を M 回引いた頻度 + 下限 1e-3. uniform 3.2 vs LLM 91.4）, Imagine-TAMP 2609.20396（VLM の順位を ε 付きの重みに. Qwen3-VL-32B の first-hypothesis 60.0, 成功 93.3. VLM なし 83.3）, O-STaR 2611.39028（HOMER+ で uniform+更新 91.74 が静的 LLM 69.13 に勝つ. LLM 事前がずれていると逆効果）, POMDP Coder 2505.02216（LLM に直接選ばせる 0.25 < uniform 0.68）.
3. 記憶：RoboMemArena 2605.10921（LIBERO, 閉じた引き出し・電子レンジ. occlusion TSR π0.5 12.7, frozen GPT-5.4 1.8, PrediMem 27.3）, SEEK 2609.38886（Search Drawer SAM2Act+ 52, SEEK 60）, SAM2Act+/MemoryBench 2501.18564（reopen_drawer 84.0 vs 48.0）, CMAR-search 2610.30606（記憶を先に, 次に LLM）, ReMEmbR 2409.13682, IQA 1712.03316（冷蔵庫・電子レンジを開けて答える. 質問を planner に渡さないと 50% = 何も開けない）.
4. 選択式の偏りの直し方：PriDe 2309.03882（並べ替え平均は記号・位置の偏りだけを消し, 中身の好みは残る＝私たちの 6 通り平均と同じ）, Calibrate Before Use 2102.09690（中身なしの入力で割る W=diag(p_cf)^-1）, PMI_DC 2104.08315（log p(y|x) − log p(y|domain)）, Batch calibration 2309.17249（全入力の平均で割る）, VLM debiasing 2403.05262（画像なしの出力で割る. 出力は画像より LLM の事前に引っ張られる）.
5. VLM に画像から直接選ばせると弱い：NOAM 2512.23739（台所写真で閉じた引き出し・棚 16〜19 個から選ぶ. Qwen2.5-VL 5%, GPT-4o 8%, random 6%, 文で入れ物を説明して LLM に聞く NOAM 23%, 人 27〜38%）.

## 判定の要点
- 入れ物の選び方を操作の成功と分けて測った研究は少ない（Imagine-TAMP の first-hypothesis 精度, AAWR の Search 点）.
- 「どこに隠すか」の正解を Qwen と別に決める必要がある（Housekeep は人手 10 件/組）. 決めないと Qwen の常識に合わせて隠すことになり循環する.
- 近い研究が 2026 年 11 月に複数出ている（COMBS, O-STaR, Knowing Where to Look）.
