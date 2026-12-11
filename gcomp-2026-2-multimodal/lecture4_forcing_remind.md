# Lecture 4 — Forcing: Teacher · Diffusion · Self-Forcing
## 장기 복습용 Remind Note

> **목적:** 강의안을 다시 펼치지 않아도 수업의 전개, 개념 사이의 인과관계, 학습 중 실제로 제기했던 질문과 정정된 이해를 복원하기 위한 복습 노트.
>
> **자료:** `멀티모달및비디오 forcing.pdf` (38쪽), `1019_forcing.txt` (강의 녹취록), 이번 강의에 관한 학습 중 질의응답.
>
> **페이지 표기:** `[p.N]`은 표지를 p.1로 세는 PDF의 실제 페이지 번호.
>
> **범위:** 강의에서 다룬 주제 및 질의응답의 확정된 이해만 기록. 사용자가 명시적으로 미해결로 남긴 DMD·SiD의 수학적 구현은 별도 미해결 노트에 기록하고, 본문에는 해당 지점을 표시함.

---

# 0. 이 강의의 문제의식: 좋은 Video DiT를 빠른 AR 모델로 만들기 [p.3–8]

앞선 World Model 강의에서 대화형 환경은 **사용자 Action → 다음 관측/비디오 → 사용자 다음 Action**이라는 Closed-loop를 요구했다. 이를 위해서는 미리 전체 미래 비디오를 확정하는 생성보다 **시간 순서에 따른 출력 및 짧은 지연시간**이 유리하다.

수업에서 제시한 비교:

| | 일반적인 Video DiT | AR 비디오 생성 |
|---|---|---|
| 생성 대상 | 주어진 영상 구간을 함께 Denoising | 앞서 만든 결과를 조건으로 다음 프레임/Chunk 생성 |
| 장점 | 높은 시각적 품질(Visual Fidelity) | 순차 출력 및 Streaming에 유리 |
| 단점 | 실시간 Streaming에 불리 | 장기 생성 시 품질·일관성 문제 |

**수업의 목표:** `Equip DiT video diffusion model with autoregressive (AR) generation capabilities` — **기존 Video DiT의 영상 품질을 최대한 유지하며 AR 순차 생성 능력을 추가**한다.

중요한 개념 구분:
- **AR**은 이전 결과를 조건으로 다음 결과를 만든다는 의미. 생성 단위는 프레임일 수도, 여러 프레임을 묶은 **Chunk**일 수도 있다.
- **Causal Attention**은 미래 시점의 토큰을 참조하지 않도록 하는 Attention 제약. 실시간성·생성 속도를 자동으로 보장하지는 않는다.
- **Forcing**은 ‘생성 오류를 힘으로 수정한다’는 뜻이 아니다. 원래 Teacher Forcing에서 **학습 중 이전 시점의 입력 조건으로 무엇을 제공하는가**를 가리킨다. 후속 연구 명칭도 이 전통을 이어받지만 세 방법이 완전히 동일한 규칙의 엄밀한 분류 체계는 아니다.

---

# 1. Teacher Forcing [p.9–11]

## 1.1 원래 언어모델/RNN에서 사용하던 방법

AR 언어모델을 학습할 때 앞 단계에서 예측한 단어가 틀려도, 다음 단어의 조건으로는 **모델 예측 대신 정답 단어**를 넣는다. 이처럼 **Ground Truth를 강제로 제공하는 방식**에서 Teacher Forcing이라는 명칭이 유래했다(교수님 녹취 설명).

## 1.2 비디오에 적용하면

비디오 시퀀스의 실제 프레임을 `x¹, x², x³`, 생성 결과를 `x̂¹, x̂², x̂³`로 표기한다.

학습 시 Teacher Forcing:

\[
\hat x^2 \sim p_\theta(x^2\mid x^1),\qquad
\hat x^3 \sim p_\theta(x^3\mid x^1,x^2)
\]

여기서 조건 `x¹, x²`는 **데이터셋에 있는 Clean Ground Truth**다. 현재 생성 중인 프레임에는 Diffusion/Flow Matching의 Noisy Target이 들어갈 수 있지만, *과거 조건 프레임*은 깨끗한 정답이다.

실제 AR 추론에서는:

\[
\hat x^2 \sim p_\theta(x^2\mid\hat x^1),\qquad
\hat x^3 \sim p_\theta(x^3\mid\hat x^1,\hat x^2)
\]

조건이 **모델 자체의 불완전한 출력**으로 바뀐다.

## 1.3 핵심 질문: Teacher Forcing이 Mismatch의 해결책인가?

**학습 중 질문:** “이게 기본적으로 처음 나왔던 방식이지? Training Condition ≠ Sampling Condition 문제를 해결하려고 나온 게 아니라, 이런 방식이 저 문제를 만든다고 이해하면 되나?”

**결론:** 맞다. Teacher Forcing은 원래 정답 과거 문맥을 제공하며 효율적으로 학습하는 기존 방식이다. 그 방식 때문에 학습에서는 깨끗한 정답 과거를 보고, 추론에서는 불완전한 생성 과거를 보는 **Training–Sampling Mismatch**가 생긴다. 이 결과가 **Exposure Bias**로 이어질 수 있다.

---

# 2. Diffusion Forcing [p.12–14]

## 2.1 무엇을 바꾸는가?

Teacher Forcing의 **Clean Ground Truth 과거 조건**을 **Noisy Ground Truth 과거 조건**으로 바꾼다.

\[
x^i_{\tau_i}=\alpha(\tau_i)x^i+\sigma(\tau_i)\epsilon_i
\]

- 위 식은 Noise Level을 설명하기 위한 일반적인 확산 표기이며, 강의안에 나온 특정 파라미터화 식은 아니다.
- 위첨자 `i`: **비디오의 프레임 번호**.
- 아래첨자 `τᵢ`: **그 프레임의 Diffusion/Denoising 시점**, 비디오 시간 인덱스가 아니다.
- **강의안 p.13:** `timesteps sampled independently for each frame`.

즉 학습 시 `τ₁, τ₂, τ₃`는 독립적으로 샘플링할 수 있으므로, 과거 프레임이 더 Noisy하고 미래 프레임이 더 Clean한 조합도 **학습 샘플에는 등장**한다.

## 2.2 p.14 ‘Conceptual figure’ 해석

- **가로축:** 비디오 시간 / 프레임 순서.
- **세로축:** Noise Level. 위는 높은 노이즈, 아래는 Clean.
- 위→아래로 이동하는 것이 **Denoising 진행**을 나타낸다(그림의 세로축 화살표와 생성 방향을 혼동하지 말 것).
- 가로로 놓인 셀들은 서로 다른 비디오 시점. 세로로 반복되는 줄은 개념적인 Denoising 상태를 나타내며 **반드시 4번 Sampling Step이라는 의미는 아님**.

세 가지 방식의 차이:

1. **Full-sequence Diffusion:** 비디오의 여러 프레임을 같은 정도의 노이즈 상태에서 공동 Denoising.
2. **Teacher Forcing:** 과거 프레임이 완성된 상태를 조건으로 다음 프레임을 생성하는 Sampling을 묘사.
3. **Diffusion Forcing:** 여러 프레임이 **서로 다른 Denoising 진행 상태**에 놓인 채, 현재 프레임이 앞선 프레임 정보를 참조하도록 Sampling할 수 있음.

p.14의 Diffusion Forcing Sampling 그림에서 서로 다른 세로 진행 단계의 프레임들이 시간축에 함께 존재한다. **비디오의 과거 프레임을 참고한다는 Causal 관계와, 각 프레임의 노이즈 수준이 다르다는 사실은 서로 구분**해야 한다.

## 2.3 학습 중 가장 중요하게 논의한 질문: ‘왜 그런 Noise Schedule이 필요한가?’

**내 질문의 실제 초점:**

> “Interaction 기반 AR 생성이든, 전체 구간 Bidirectional 생성이든, 실제 추론에서 과거 프레임이 미래 프레임보다 더 큰 Noise Level을 갖는 뒤죽박죽인 스케줄이 **왜 필요하냐**? 가능하다는 설명이 아니라 *실제 필요한 용례*가 있느냐?”

여기서 **학습의 Noise Sampling**과 **추론의 Noise Schedule**을 분리해야 한다.

| 구분 | Diffusion Forcing |
|---|---|
| **학습** | 프레임마다 Noise Level을 **독립적으로 무작위 샘플링** |
| **추론** | 목표에 맞게 Denoising 진행 순서를 설계. 강의 p.14는 서로 다른 진행 상태의 프레임을 다루는 예를 제시 |

**정정한 이해:**
- 독립적인 Random Noise Level 학습이 가능하다고 해서, **추론에서도 무작위로 과거에 더 큰 Noise를 주는 불규칙 스케줄이 필요하다는 뜻은 아니다.**
- 정상적인 순방향 생성에서 의도적으로 과거를 다시 더 Noisy하게 만들 이유를 **당시 설명에서 제시하지 못했다**. 일반적인 예시는 과거 프레임의 Denoising이 더 진행된 순서다.
- 프레임마다 `Denoising Step 수`(예: 10회/30회)를 다르게 쓰는 것과, 동일한 순간에 각 프레임의 **Noise Level/진행 상태가 다른 것**도 별개다.
- Diffusion Forcing은 **독립적 Noise Level 조합을 학습해 여러 생성 스케줄을 다룰 수 있게 한다**는 방법론이지만, 이것이 모든 AR World Model에서 반드시 필요하다는 뜻은 아니다.
- 내가 질문했던 *과거가 미래보다 더 시끄러운 불규칙 추론 스케줄의 필요성*은 강의안으로 정당화되지 않는다. **가능성을 필요성처럼 설명하지 않는다.**

## 2.4 Diffusion Forcing의 한계 [p.15–16]

과거 조건이 Noisy하더라도 여전히 출발점은 **실제 데이터의 Ground Truth 프레임**이다. 그러므로 직접 생성한 과거 결과를 조건으로 하는 실제 추론과 불일치할 수 있다.

슬라이드 요약:

> `Frame-wise denoising loss → Exposure bias (Error accumulation)`

이는 Diffusion Forcing도 **Exposure Bias를 완전히 해결하지 못한다**는 강의상의 문제 제기다.

---

# 3. Self-Forcing: Self-Rollout [p.17–18]

## 3.1 핵심 전환

**학습할 때도 직접 생성한 이전 프레임을 다음 프레임의 조건으로 사용**한다.

```text
Teacher Forcing 학습
정답 F1 ──→ F2 예측
정답 F1, F2 ──→ F3 예측

Self-Forcing 학습
생성 F̂1 ──→ F̂2 생성
생성 F̂1, F̂2 ──→ F̂3 생성
```

이처럼 모델의 출력으로 다음 입력을 만들어 시퀀스를 계속 생성하는 것을 **Self-Rollout**이라고 한다. 교수님은 이를 **사전학습된 모델을 AR로 전환하는 Post-training** 맥락으로 설명했다.

## 3.2 학습 중 직접 정리한 두 문장

> **Teacher Forcing:** 생성된 영상과 실제 영상의 차이를 줄이도록 학습한다. 생성할 때 사용하는 이전 프레임 조건은 **실제 영상(Ground Truth)**이다.
>
> **Self-Forcing:** 학습의 궁극적인 목적은 생성 영상의 품질을 높이는 것으로 같지만, 이전 프레임 조건에 **모델이 직접 생성한 프레임**을 사용한다.

**주의:** 생성 품질을 높인다는 최종 목적이 같다고 해서 **Loss 함수까지 동일한 것은 아니다.** Self-Forcing 논문은 뒤에서 Holistic Distribution Matching을 사용한다.

## 3.3 여기서 ‘Forcing’이 정확히 무엇인가?

- Teacher: 모델이 잘못 생성한 경우에도 **정답 과거 조건을 강제로 넣는다**.
- Diffusion: 정답 과거 프레임에 **노이즈를 넣고 Noise Level을 독립 샘플링**한다.
- Self: **모델이 직접 생성한 과거 조건**을 사용한다.

‘틀린 부분을 나중에 정답으로 수정한다’가 아니라 **학습 시 후속 생성에 사용하는 조건을 어떻게 구성하는가**가 주된 구분점이다. AR 자체의 유무를 구분한 이름도 아니다.

---

# 4. KV Cache를 학습에도 적용 [p.19–21]

## 4.1 기본 원리

\[
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\]

이미 처리한 과거 토큰/프레임의 **K,V를 메모리에 저장**하고, 새로운 현재 토큰의 Q가 과거 K,V를 참조할 때 재사용한다.

\[
\operatorname{Attention}\bigl(Q_3,[K_1,K_2,K_3],[V_1,V_2,V_3]\bigr)
\]

왜 Q는 캐시하지 않는가? **과거 Q₁,Q₂는 과거 위치의 출력을 계산할 때 이미 사용했고, 다음 위치의 출력을 계산할 때 필요하지 않다.** 새로운 프레임/토큰에 대한 Q는 해당 시점에 새로 계산한다.

**학습 vs 추론:**
- Teacher Forcing식 병렬 학습: 전체 입력이 이미 주어지므로 Q,K,V를 배치로 계산할 수 있어, 순차 KV Cache가 필수적이지 않다.
- AR 추론: 미래 토큰이 아직 없으므로 현재 토큰의 Q,K,V를 계산하고 과거 K,V를 누적해 재사용한다.
- Self-Forcing: **학습에서도 AR Self-Rollout과 KV Cache를 사용**하여 추론과 유사한 생성 과정을 수행한다.

**정정해야 할 과거 표현:** KV Cache가 Attention의 수학적 원리나 예측 결과를 바꾸는 것이 아니다. **같은 조건에서 유효한 K,V를 재사용하면 계산을 덜 하는 것**이다. Self-Forcing의 학습 조건 변화(Generated Frame 사용)와 KV Cache(계산 재사용)는 **서로 다른 차원의 특징**이다.

## 4.2 여러 레이어에서 다른 프레임 정보가 K,V에 반영되는가?

Transformer Layer 1에서는 위치별 입력 Hidden State로 선형 투영해 K,V를 만든다.

\[
K_i^{(1)}=H_i^{(0)}W_K^{(1)},\quad
V_i^{(1)}=H_i^{(0)}W_V^{(1)}
\]

하지만 다음 레이어에서는 이전 레이어의 Attention 출력이 Hidden State에 포함되므로 **다른 프레임의 정보가 K,V에 간접 반영될 수 있다**.

\[
K_i^{(2)}=H_i^{(1)}W_K^{(2)}
\]

- **Causal Attention:** 과거 프레임 `i`는 **미래 프레임 j>i**를 참조할 수 없다. 따라서 단순히 미래 프레임이 새로 추가된 것만으로 과거의 K,V는 변하지 않는다.
- **Bidirectional Attention:** 과거 프레임이 미래 프레임도 참고할 수 있으므로 윈도우 구성 변화가 과거 Hidden State 및 깊은 레이어의 K,V를 바꿀 수 있다.
- **단,** Causal이더라도 *윈도우 왼쪽의 과거 문맥을 제거한 뒤 다시 처음부터 계산*하면 해당 프레임의 Hidden State가 달라질 수 있다. 따라서 ‘새 미래가 추가됨’과 ‘기존 과거가 제거됨’은 구별해야 한다.

**내 질문의 연쇄:** “프레임별 K,V가 다른 프레임의 K,V를 참고해서 만들어지나?” → 여러 Layer를 거치면 정보가 반영될 수 있음을 확인. “왜 Q는 재사용하지 않나?” → 과거 Q는 새로운 위치 출력에 필요 없음. “Q를 처음에 Batch로 모두 만드나?” → 병렬 학습은 가능하지만 순차 추론에서는 미래 입력이 아직 없어 미리 만들 수 없음.

## 4.3 수업에서 언급한 실행상의 차이

교수님은 `[p.21]`에서 Self-Forcing 학습이 AR 추론을 모방하면서 KV Caching을 사용하는 점을 강조했다. 복잡한 Attention Mask가 효율적인 Attention Kernel 실행에 불리할 수 있다는 설명도 덧붙였다. 다만 **KV Cache 그 자체가 Loss를 줄여주거나 생성의 정답성을 자동으로 개선한다는 주장은 아니다.**

---

# 5. Holistic Distribution Matching Loss [p.22]

## 5.1 왜 Frame-wise Denoising과 다른가?

기존 방식은 프레임별 노이즈/속도장 예측 오차를 누적한다. 예를 들어 개념적으로:

\[
\mathcal L_{\mathrm{frame}}=\sum_{i=1}^{N}\mathcal L_{i,\mathrm{denoise}}
\]

Self-Forcing에서는 **모델이 AR로 만들어낸 비디오 시퀀스 전체**를 하나의 학습 대상으로 삼아 **실제 영상 시퀀스의 분포**와 맞추려 한다.

\[
\mathcal L_{\mathrm{holistic}}\;\sim\;D\left(p_{\mathrm{data}}(X),p_\theta(X)\right),\quad X=(x^1,\ldots,x^N)
\]

이 식은 슬라이드의 **분포 정합 목표를 개념적으로 표기한 것**이며, `D`의 실제 계산법을 정의한 완전한 구현 Loss가 아니다.

- 프레임별 Loss의 합계는 각 프레임이 개별적으로 노이즈 예측을 잘 하는지를 본다.
- 비디오 전체의 분포 정합은 생성된 **프레임들의 결합분포(joint distribution)**를 학습 대상으로 삼는다. 단일 프레임이 그럴듯해도 프레임 간 이동·물체 상태가 부자연스러울 수 있다는 문제의식과 연결된다.
- 이것이 **영상 전체와 한 개의 실제 영상을 픽셀 단위로 비교하는 단순 MSE**라는 뜻은 아니다.

## 5.2 ‘그럼 실제 Loss는 어떻게 계산하지?’

학습 중 실제 질문: “생성된 비디오 시퀀스 전체에 대한 Distribution Matching Loss를 **어떻게 수식화해서 Loss로 만들지? 프레임별 Loss의 단순 합계가 아니라고?**”

Self-Forcing 논문 맥락에서 언급된 구현 계열:
- **DMD:** Distribution Matching Distillation.
- **SiD:** Score Identity Distillation.
- **GAN:** 판별기를 이용한 분포 비교.

이들은 **전체 시퀀스 분포 차이라는 추상적 목표를 계산 가능한 학습 신호로 바꾸는 방법**이다. 단순히 Frame Loss를 합하는 것과 구별된다. **DMD·SiD의 구체적 수학적 유도와 계산 절차는 사용자 요청에 따라 미해결로 보류했다.**

---

# 6. Long Video Generation with Rolling KV Cache [p.23–26]

## 6.1 문제 설정

과거 프레임 K,V를 무한히 저장하면 긴 비디오에서 **GPU 메모리 사용량이 계속 커진다**. 그래서 최근 프레임 `L`개만 유지하는 **Sliding Window**를 사용한다.

```text
Window 1: [F1 F2 F3 F4]
Window 2: [   F2 F3 F4 F5]
                └─ 겹치는 프레임
```

**Rolling KV Cache:** 오래된 캐시를 버리고, 겹치는 프레임의 유효한 K,V는 **다시 계산하지 않고 유지**하며 새 프레임의 K,V를 추가한다.

## 6.2 p.24–26 그림 (a)/(b)/(c)의 차이

| 그림 | 비교 대상 | Sliding Window 이동 시 |
|---|---|---|
| **(a)** | Bidirectional Sliding Window | 프레임들의 표현이 서로 영향을 주므로 기존 K,V를 그대로 유지하기 어려움. 그림에서 전체 윈도우를 반복 계산 |
| **(b)** | Causal Sliding Window **with KV recomputation** | 겹치는 프레임 K,V를 다시 계산하는 **비교 구현** |
| **(c)** | Causal Sliding Window **with Rolling KV Cache** | 겹치는 프레임의 유효한 K,V를 유지·재사용, 오래된 캐시 제거 |

수업 슬라이드 p.23의 표기:

\[
(a)\;O(TL^2),\qquad(b)\;O(L^2+TL),\qquad(c)\;O(TL)
\]

여기서 `T`는 Denoising Steps, `L`은 Window Size. **이것은 강의안의 해당 그림에서 설정한 복잡도 비교**로, 모든 Transformer 구현에 무조건 적용되는 일반 법칙으로 외우지는 않는다.

## 6.3 가장 깊게 논의한 질문: ‘(b)도 Causal인데 왜 다시 계산하나?’

> “a, b, c 모두 Sliding인데 왜 마지막 것만 재계산하지 않지? 앞의 것도 캐시하면 되잖아. (b)는 Bidirectional도 아닌데 왜 재계산?”

정리:

1. **(a)의 주요 제약:** Bidirectional에서는 뒤의 프레임이 기존 프레임의 표현에도 영향을 줄 수 있으므로, 윈도우가 변경되면 기존 Layer 표현 및 K,V가 무효가 될 수 있다. **Bidirectional 자체가 캐시라는 개념을 절대 불가능하게 하는 것은 아니지만, AR에서처럼 단순히 고정된 과거 KV를 누적하는 방식과는 맞지 않는다.**
2. **(b)는 Causal:** 새로운 **미래** 프레임이 추가되는 것만으로 과거 K,V가 변경되지는 않는다. 따라서 **Causal Attention이라는 이유만으로 재계산이 필수인 것은 아니다.**
3. **다만 맥락 변화 주의:** Window 이동으로 과거 프레임을 제거하고, 남은 프레임의 Hidden State를 새 윈도우 기준으로 **처음부터 재계산**한다면 결과가 바뀔 수 있다. 어떤 K,V를 언제 고정해 재사용하는지는 구현과 모델의 조건에 달려 있다.
4. **(c)**는 이 강의의 비교에서 **실제 AR 순차 생성으로부터 생성된 과거 KV를 유지**해 겹치는 부분의 재계산 비용을 없애는 방식이다.

**교수님 설명의 한계:** 녹취에서 (a)가 공동 생성/Bidirectional이라 캐시하기 어렵다는 점, (b)가 겹치는 프레임의 KV를 재계산한다는 점은 언급했다. **(c)의 구체적 내부 설계에 대해서는 교수님이 “이거 방식을 조금 까먹었어요 ... 각자 논문에서 찾아보시는 걸로”라고 하며 상세 설명을 보류했다.** 따라서 강의만으로 (b)/(c) 차이의 모든 구현 세부를 확정하지 않는다.

## 6.4 Window Size와 장기 일관성의 Trade-off

**내 질문:** “오래된 KV를 버리면 새 토큰의 정확도가 줄어들지 않나?”

그럴 수 있다. 과거에 보였던 인물·물체가 한동안 보이지 않다가 다시 등장하면, 오래된 K,V가 사라진 탓에 외형·상태를 정확히 복원하기 어려울 수 있다.

- Window 작음 → 메모리·연산 절감, 장기 문맥 참조 감소.
- Window 큼 → 오래된 문맥에 접근 가능, 메모리·연산 증가.
- 일부 과거 정보는 최근 프레임에 남을 수 있지만 **원본 과거 정보의 완전한 보존을 보장하지 않는다**.

**결론:** Rolling KV Cache는 직접적으로 정확도를 높이는 방법이 아니라 **계산·메모리 효율과 기억 범위 사이의 타협**이다.

---

# 7. 구현 설정 및 Frame-wise / Chunk-wise AR [p.27]

| 항목 | 강의안 설정 |
|---|---|
| Backbone | **Wan2.1 T2V** |
| Denoising Steps | **4-step** |
| Frame-wise AR | 프레임을 하나씩 AR 생성 |
| Chunk-wise AR | **Chunk Size = 3**, 세 프레임을 묶어 생성 |
| DMD 학습 | **64×H100에서 약 1.5시간 수렴**(논문 실험 보고) |

```text
Frame-wise: F1 → F2 → F3 → F4 → F5 → F6
Chunk-wise: [F1 F2 F3] → [F4 F5 F6]
```

**중요:** AR은 프레임을 반드시 하나씩 완성해야 하는 정의가 아니다. **Chunk 단위 AR**도 가능하다.

---

# 8. 정량·정성 비교와 Ablation Study [p.28–32]

## 8.1 정량 지표

- **Throughput (FPS)**: 초당 생성한 프레임 수. 높을수록 좋다.
- **Latency (s)**: 하나의 결과 출력까지 걸리는 지연시간. 낮을수록 좋다.
- **VBench:** 영상의 Total/Quality/Semantic 점수. 높을수록 좋다. 교수님은 세부 지표 암기보다는 대략적인 품질 비교 도구라는 정도로 다뤘다.

강의안 p.28–29의 대표 수치:

| 모델 | FPS↑ | Latency(s)↓ | VBench Total↑ |
|---|---:|---:|---:|
| Wan2.1 | 0.78 | 103 | 84.26 |
| CausVid | 17.0 | 0.69 | 81.20 |
| **Self-Forcing, Chunk-wise** | **17.0** | **0.69** | **84.31** |
| **Self-Forcing, Frame-wise** | **8.9** | **0.45** | **84.26** |

수치의 개별 비교에는 모델별 구현·해상도·지연 측정 조건 차이가 있을 수 있으므로 **모든 수치가 엄밀하게 동일 조건임을 보장하는 것처럼 해석하지 않는다**.

## 8.2 Throughput과 Latency가 다르게 움직이는 이유

- **Frame-wise**는 한 번에 한 프레임만 완성하므로 **첫 프레임을 더 빨리 출력**할 수 있다 (`0.45 s`).
- **Chunk-wise**는 한 번에 세 프레임을 완성하느라 **한 Chunk 출력까지는 더 오래 걸리지만** (`0.69 s`), 한 번의 생성으로 여러 프레임을 얻어 **전체 FPS가 높다** (`17.0 vs 8.9`).

이 차이는 Interactive World Model에서 **입력 반응 지연시간**과 **영상의 연속 출력 속도**를 별도로 평가해야 한다는 점과 연결된다.

## 8.3 Qualitative Comparison [p.30–31]

Wan2.1, SkyReels-V2, CausVid, Self-Forcing 결과를 `t=0 s`, `t=2.5 s`, `t=5 s` 장면으로 비교. 강의안의 강조점은 **Wan2.1 기반 모델과 유사한 Visual Fidelity를 유지하면서 빠른 스트리밍을 가능하게 한다**는 것이다. 그러나 정지 장면 몇 개만으로 시간적 일관성을 완전히 검증할 수는 없다.

## 8.4 Ablation Study [p.32]

강의안의 **Chunk-wise 4-step** 비교:

| 조합 | VBench Total |
|---|---:|
| Diffusion Forcing + DMD | 82.76 |
| Teacher Forcing + DMD | 82.32 |
| **Self-Forcing + DMD** | **84.31** |
| Self-Forcing + SiD | 84.02 |
| Self-Forcing + GAN | 83.88 |

**같은 DMD를 쓰더라도 Self-Forcing이 비교군보다 높은 성능**을 보이므로, Loss의 이름만 바꾼 결과라기보다 **Self-Rollout 학습 방식의 기여**도 시사한다. 교수님은 **Self-Forcing + DMD**가 가장 좋은 조합이라는 점을 강조했다.

---

# 9. 응용과 후속 연구 [p.33–36]

## 9.1 ‘Any-conditional DiT → Real-time Streaming’ [p.33]

조건부 영상 모델에 적용할 수 있는 예시:

- Tracking / Trajectory-conditioned Video
- Depth-conditioned Video
- Skeleton-conditioned Video
- Bounding-box-conditioned Video
- Audio-to-Video
- Video Inpainting

**수업의 취지:** 이미 다양한 조건으로 영상을 생성할 수 있는 DiT를, Self-Forcing 스타일 학습을 활용해 **실시간 순차 출력이 가능한 모델**로 발전시키는 방향이다. 단순히 이 기법 하나만 붙이면 실시간성이 자동 보장된다는 뜻은 아니다.

## 9.2 MotionStream [p.34]

강의안의 요약:

\[
\text{MotionStream}=\text{MotionPrompting}+\text{Self-Forcing-style score distillation}
\]

실시간 영상 생성에서 표정/동작 제어의 사례로 소개. 강의에서 구체적인 학습 식을 파고들지는 않았다.

## 9.3 Self-Forcing 이후 [p.35–36]

강의안은 **CausVid, Self-Forcing, LongLive, Rolling Forcing, Deep Forcing, Pack Forcing** 생성 결과를 나란히 비교하며, Self-Forcing을 Forcing 계열의 **초기 연구**로 소개한다. p.36에는 Memory Forcing, Reward Forcing, Light Forcing, Context Forcing, Relax Forcing, Anchor Forcing, FloodDiffusion 등 후속 주제도 나열된다.

교수님은 **각 논문 내부 방법론을 상세히 가르치기보다, 빠르게 후속 연구가 확장되고 있다는 사실**을 강조했다. 특정 예시에서 Self-Forcing이 눈에 띄게 붕괴한 장면이 제시되더라도, **그 한 장면만으로 일반적인 성능 우열을 확정하지 않는다**.

p.37–38은 중간고사 안내와 강의 종료다.

---

# 10. 시험·장기 복습을 위한 연결 구조

```text
[문제] 기존 Video DiT는 높은 Visual Fidelity, AR은 Streaming에 유리
                         │
                         ▼
             Teacher Forcing [p.9–11]
             Clean GT 과거 프레임을 조건으로 학습
                         │
                         ▼
             Diffusion Forcing [p.12–14]
             과거 GT 프레임에 다양한 Noise Level 적용
                         │
                         ▼
             공통 한계 [p.15–16]
             학습은 (Noisy) GT, 추론은 모델 생성 결과
             → Exposure Bias / Error Accumulation
                         │
                         ▼
             Self-Forcing [p.17–18]
             학습에서도 자기 생성 결과를 다음 조건으로 사용
                         │
          ┌──────────────┴───────────────────┐
          ▼                                  ▼
  KV Cache / Rolling [p.19–26]      Holistic Loss [p.22]
  AR 처리 효율·길이 확장             시퀀스 전체 분포를 학습
          │                                  │
          └──────────────┬───────────────────┘
                         ▼
              Frame-/Chunk-wise AR [p.27]
              속도·지연·품질 실험 [p.28–32]
              실시간 조건부 생성 응용 [p.33–36]
```

## 꼭 기억할 7문장

1. **Forcing의 원뜻은 학습 중 후속 생성에 제공하는 이전 시점의 조건을 통제한다는 것**이다.
2. **Teacher Forcing**은 Clean Ground Truth 과거 프레임을 조건으로 하며, 이것이 Training–Sampling Mismatch의 원인 중 하나다.
3. **Diffusion Forcing**은 GT 프레임마다 독립적으로 Noise Level을 샘플링해 다양한 상태를 학습한다. 학습의 무작위 조합이 곧 추론의 필수 스케줄을 뜻하지는 않는다.
4. **Exposure Bias**는 모델이 실제 추론에서 자기 자신의 불완전한 이전 결과에 조건화하면서 오류가 누적될 수 있는 문제다.
5. **Self-Forcing**은 학습에서도 자기 생성 결과를 재사용하는 **Self-Rollout**으로 이 차이를 직접 완화한다.
6. **KV Cache**는 과거 K,V의 계산을 재사용하는 최적화이고, **Rolling KV Cache**는 Sliding Window에서 캐시를 유지하면서 오래된 항목만 제거한다. 정확도 개선을 직접 보장하지 않는다.
7. **Holistic Distribution Matching**은 개별 프레임 Denoising 오차의 단순 합이 아니라 **생성된 비디오 시퀀스의 결합분포**를 실제 영상 분포에 맞추려는 목표다.

---

## 별도 미해결 학습 기록

사용자가 **명시적으로 보류하기로 한 것**은 **DMD·SiD의 실제 Loss 유도 및 계산 방법**이다. 자세한 기록은 `lecture4_forcing_insights_unresolved.md` 참조. 이 문서에는 명시적으로 지정하지 않은 기술적 의문을 임의로 미해결 항목에 추가하지 않았다.
