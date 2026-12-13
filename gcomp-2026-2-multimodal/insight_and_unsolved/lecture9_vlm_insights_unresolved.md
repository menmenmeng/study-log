# 9강 VLM — 개인 인사이트 및 미해결 개념

> 강의 중 사용자가 **명시적으로 인사이트 또는 미해결 개념으로 지정한 항목만** 기록한다. 단순한 이해·흥미 표현을 임의로 추가하지 않는다.

## 미해결 개념 1 — SigLIP Loss 변경의 성능 개선 원리

- **강의자료:** `멀티모달및비디오 09 vlm.pdf` p.11 — *SigLIP: Sigmoid Loss for Language-Image Pre-Training*.
- **당시 질문:** “CLIP과 SigLIP이 결론적으로 동일한 목표를 갖는데, Pairwise Sigmoid로 Loss를 바꾼 것이 왜 더 좋은 학습 결과를 만드는가? 직관적으로 와닿지 않는다.”
- **현재 이해:** CLIP은 Softmax로 Batch의 여러 Image–Text Pair를 **서로 경쟁시키는 상대적 비교**를 수행한다. SigLIP은 Pairwise Sigmoid로 **각 Image–Text Pair의 Positive/Negative 분류 Loss**를 계산한다.
- **아직 미해결:** 이러한 차이가 학습 최적화, Gradient, Batch Size/Negative 구성, Downstream 성능 개선에 **왜 유리한지**의 구체적인 작동 원리.
- **상태:** 추후 심화 학습 대상으로 **명시적으로 보류함**. 단순히 “SigLIP이 실험에서 좋았다”는 설명으로 해결된 것이 아님.

## 이번 9강에서 명시적으로 새로 지정한 개인 인사이트

없음. Q/K/V Projection, Patch Feature 재사용, VLM Connector, Token 압축 등은 학습 과정에서 이해하거나 토론한 내용이지만 이번 강의에서는 사용자가 별도로 인사이트라고 지정하지 않았다.
