# Lecture 4 — Forcing: 개인 인사이트 및 미해결 개념

> **기록 원칙:** 사용자가 학습 중 **명시적으로 개인 인사이트 또는 미해결·추후 공부할 개념으로 지정한 항목만** 적는다. 수업 내용 및 이미 해결된 질문은 `lecture4_forcing_remind.md`에 기록한다.
>
> **기준 자료:** `멀티모달및비디오 forcing.pdf`, `1019_forcing.txt` 및 학습 중 대화.

## 1. 명시적으로 지정한 개인 인사이트

현재 없음. 이해하고 넘어간 기술 내용은 임의로 별도 인사이트로 승격하지 않는다.

## 2. 명시적으로 지정한 미해결·심화 학습

### 2.1 DMD · SiD가 Holistic Distribution Matching Loss를 계산하는 방법

- **출처:** `멀티모달및비디오 forcing.pdf` **p.22 — Holistic Distribution Matching Loss**. 관련 실험 p.32.
- **출발 질문:** “생성된 비디오 시퀀스 전체에 대한 Distribution Matching Loss를 어떻게 수식화해서 Loss로 만들지? Frame별 Loss의 단순 합계가 아니라고?”
- **현재까지 이해:** Self-Forcing은 프레임별 Denoising Loss를 단순 합산하는 방식과 구별되는 **전체 비디오 시퀀스 분포 정합**을 목표로 한다. DMD(Distribution Matching Distillation), SiD(Score Identity Distillation), GAN 등이 구현 계열로 언급되었다.
- **나중에 공부할 것:** (1) DMD에서 실제 데이터 분포와 생성 분포의 Score를 어떻게 추정하고 Gradient를 정의하는가, (2) SiD의 Score Identity와 Fisher Divergence가 어떤 관계인가, (3) 각 Loss가 생성 영상 전체에 대해 모델 파라미터로 어떻게 역전파되는가, (4) DMD·SiD·GAN의 실질적 차이와 적용 조건.
- **상태:** **미해결 — 사용자가 명시적으로 심화 학습을 보류함.**

---

**제외한 내용:** Diffusion Forcing의 Noise Sampling과 추론 Schedule의 차이, Self-Forcing 정의, Q를 캐싱하지 않는 이유, Rolling KV Cache의 장기 문맥 Trade-off, Causal과 Bidirectional에서 K,V가 달라지는 이유 등은 학습 중 이해한 내용이므로 별도 미해결 목록에 기록하지 않았다. 모두 Remind Note에 포함했다.
