# Lecture 3 — World Models / World Models for RL
## 장기 복습용 Remind Note

> **목적:** 강의안을 다시 보지 않고도 강의의 논리적 흐름, 공식적 개념, 공부하면서 실제로 물었던 질문과 정정된 이해를 떠올릴 수 있도록 정리한다. 단순한 슬라이드 나열이 아니다.
>
> **자료:** `멀티모달및비디오 world models.pdf` (34쪽), `멀티모달및비디오 world models for RL.pdf` (25쪽), `1012_world_models.txt` (강의 녹취록), 학습 중 Q&A.
>
> **페이지 표기:** `[WM p.N]` = World Models PDF, `[RL p.N]` = World Models for RL PDF. **표지는 1쪽으로 센 실제 PDF 페이지.**
>
> **범위:** 이번 강의에서 배운 개념과 그 이해 과정만 기록한다. 응용 아이디어 및 미해결·심화 학습 질문의 **독립된 목록은 이 문서에 포함하지 않는다.**

---

# 0. 이 강의의 질문은 무엇이었나?

앞선 강의에서는 **Flow Matching으로 노이즈를 데이터로 바꾸는 생성 방법**, **Video VAE와 시공간 Attention으로 비디오를 생성하는 구조**, **Text·Image·Trajectory·Camera·Action을 조건으로 주는 방식**을 배웠다.

그런데 이제 단순히 정해진 조건에 맞는 영상을 완성하는 것만으로 충분하지 않다.

- 사용자가 **지금** 행동하면 그 행동의 결과가 다음 화면에 반영되어야 한다.
- 사용자는 생성된 화면을 보고 **다음 행동을 다시 선택**할 수 있어야 한다.
- 세계가 보이지 않는 동안에도 물체가 갑자기 사라지거나 물리적으로 불가능한 변화가 발생하지 않기를 기대한다.
- 이렇게 만든 세계를 **로봇·게임 Agent를 훈련하는 환경**으로도 활용하고 싶다.

따라서 이번 강의는 다음 두 덩어리로 이해하면 된다.

```text
[Part A] 비디오 생성 → 상호작용 가능한 World Model
    Action conditioning / Closed-loop
    → Causal / Real-time / Unbounded length
    → 물리적·공간적 일관성
    → 멀티모달 World Model 활용

[Part B] World Model → RL Agent의 학습 환경
    의사결정에 필요한 세계 표현
    → Vision + Memory + Controller
    → Dreaming (latent rollout)
    → Cheating 문제 / Temperature 조절
```

**내가 정리한 강의의 핵심:** World Model의 역할을 *“사용자가 실시간으로 Action을 입력하면 그에 대응하는 변화된 비디오 세계를 생성하고, 생성 결과를 다시 보고 행동을 선택할 수 있도록 하는 모델”*로 받아들였다. 이것은 **이 강의가 채택한 Interactive World Model의 정의**에 가깝다. 모든 World Model 연구가 반드시 실시간 비디오를 생성해야 한다는 보편적 정의는 아니다.

---

# 1. 기존 비디오 생성과 Interactive World Model의 차이 [WM p.9–12]

## 1.1 Same machinery — different interface

교수님의 문구는 **“Same machinery — different interface”**다. 기존 Video Diffusion/Flow Matching의 생성 기술을 활용하면서, 입력·출력과 상호작용 방식이 바뀐다는 뜻이다.

기존 Text-to-Video:

\[
\text{Text, 기타 미리 주어진 조건}\longrightarrow\text{Video}
\]

Action-conditioned Video Model에서도 전체 Action Sequence를 미리 전달할 수 있다.

\[
(o_0,a_0,a_1,\dots,a_{T-1})\longrightarrow(o_1,\dots,o_T)
\]

그러나 **Interactive World Model**은 다음 과정을 반복한다.

\[
(o_t,a_t)\longrightarrow\hat o_{t+1}
\]

\[
\hat o_{t+1}\longrightarrow\text{사용자의 다음 Action }a_{t+1}
\]

이 식은 이해를 위한 단순화다. 실제 모델은 과거 관측, 내부 상태, 언어 지시 등을 추가로 사용할 수 있다.

## 1.2 Open-loop vs Closed-loop

| 구분 | Open-loop | Closed-loop |
|---|---|---|
| 조건 | 생성 **전에** 전체 조건을 확정 | 생성 결과를 **보고** 다음 조건 결정 |
| 예시 | 전체 방향키 순서를 미리 제공 | 오른쪽으로 이동 → 화면 확인 → 왼쪽으로 수정 |
| 핵심 | 피드백 없이 생성 | **출력 → 새로운 입력**의 피드백 |

**내가 앞 강의에서 정리했던 What × When과 연결:** `Action`이라는 데이터 종류 자체가 Closed-loop를 뜻하지 않는다. **Action Sequence를 미리 주면 Open-loop**일 수도 있다. 이번 강의는 *새로운 Action이 결과를 확인한 뒤 들어오는 경우*에 주목한다.

교수님은 페인트 롤러가 방향키에 따라 움직이는 예시로 설명했다. 전체 키 입력을 미리 주는 것과, 방금 생성된 화면을 보고 실제로 키를 누르는 것은 다르다.

---

# 2. Interactive World Model의 세 가지 요구사항 [WM p.13]

| 요구사항 | 정의 | 필요한 이유 |
|---|---|---|
| **Causal** | 시점 \(t\)를 생성할 때 아직 없는 \(t+1\) 이후의 정보를 참조하지 않음 | 다음 Action과 미래 관측을 아직 모르기 때문 |
| **Real-time** | 빠른 생성 및 반응 | 사용자가 기다리지 않고 상호작용해야 함. 강의안은 약 **16 fps** 제시 |
| **Unbounded length** | 제한된 Context로도 장시간 계속 생성 | 사용자가 언제 종료할지 미리 정해지지 않음 |

**중요한 구분:** Causal, Real-time, Unbounded length는 서로 다른 요구사항이다. Causal Mask만 적용했다고 속도가 빨라지거나 Context 문제가 자동으로 해결되는 것은 아니다.

## 2.1 AR Video Generation과 Causal Attention [WM p.14–16]

Autoregressive Generation은 앞서 생성한 결과를 바탕으로 다음 결과를 만든다.

\[
\hat o_1\rightarrow\hat o_2\rightarrow\hat o_3\rightarrow\cdots
\]

Causal Attention은 **미래 토큰에 대한 Attention을 Mask**한다. 한 프레임이 여러 Spatial Token으로 구성되어도, 프레임 단위로 미래 시점의 토큰만 차단하도록 설계할 수 있다.

**내 질문:** “이건 GPT에서 사용하는 Masked Attention과 거의 동일하지 않나?”

**확인한 답:** **원리는 같다.** GPT는 미래 텍스트 토큰을 가리고, AR Video Model은 미래 프레임/프레임 토큰을 가린다. AR은 *순차적으로 생성하는 방식*, Causal Attention은 *미래 참조를 금지하는 연산 구조*이므로 동일한 용어는 아니다.

---

# 3. Causal Attention만으로는 해결되지 않는 문제 — Forcing [WM p.17]

강의안 문구:

> **Training condition != Sampling condition**

- **Training:** 실제 데이터셋의 과거 프레임을 조건으로 다음 상태를 학습할 수 있다.
- **Sampling:** 앞서 모델이 **직접 생성한 프레임**을 다음 생성의 조건으로 사용한다.

\[
\text{Training: }p_\theta(o_{t+1}\mid o_t^{\text{real}},\dots)
\]
\[
\text{Sampling: }p_\theta(o_{t+1}\mid \hat o_t^{\text{generated}},\dots)
\]

모델이 만든 \(\hat o_t\)에는 오차가 있을 수 있다. 긴 Rollout에서는 그 오차가 다음 조건으로 반복 입력되어 증폭될 수 있다.

**내가 이해한 구분:**

- **Causal Mask:** 미래의 정보를 몰래 참조하지 못하게 한다.
- **Forcing의 문제:** 과거 정보만 보도록 했더라도, 그 과거가 *실제 데이터인지 모델 생성값인지*에 따라 입력 분포가 달라진다.

교수님은 여기서 문제를 소개하고, Teacher Forcing·Self-Forcing 등 구체적인 해결책은 **다음 Forcing 강의로 넘겼다.** 따라서 이번 강의에서는 세부 알고리즘까지 이해한 것으로 처리하지 않는다.

---

# 4. “World Model”이라면 무엇이 더 필요할까? [WM p.19–21, p.29–30]

교수님이 Video Model과 World Model을 비교하며 제시한 두 성질:

1. **Conditioned on actions** — 사용자의 Action을 반영한 상태 변화
2. **Physically plausible** — 실제 세계에서 일어날 법한 변화

예를 들어 무거운 추가 쿠션 위에 놓이면 쿠션이 눌리고, 가벼운 종이는 그와 다른 반응을 해야 한다. 영상이 선명하고 부드러워도 무게·접촉·충돌 결과가 잘못되면 World Model로 사용하기에 부족하다.

| 구분 | 평가하는 것 |
|---|---|
| Visual quality | 장면이 시각적으로 자연스러운가 |
| Temporal consistency | 프레임 사이의 외형·정체성이 유지되는가 |
| Physical plausibility | 상호작용 결과가 물리적으로 납득 가능한가 |

**내 질문:** “주변 환경의 충돌이나 다른 객체 반응이 물리적으로 맞는지 명확한 정답이 없는데, 어떻게 더 잘하도록 설계하나?”

**학습한 범위의 답:** 실제 물리 파라미터를 모두 라벨링해서 손실을 계산하는 것만이 방법은 아니다. 객체 제어·공간 메모리 등의 구조를 제공하고, 나머지 상호작용은 데이터로 학습한 비디오 모델이 생성하게 할 수 있다. 다만 **그럴듯한 반응과 물리적으로 정확한 반응은 구분해야 하며, 후자가 보장되는 것은 아니다.** 교수님도 물리적 생성 및 평가의 어려움을 다음 강의 주제로 남겼다.

---

# 5. Physical AI의 모델을 통합하려는 접근 — Cosmos 3 [WM p.22–28]

## 5.1 Separate models? → One model!

기존 Physical AI의 기능을 다음처럼 나눠 설명했다.

\[
\text{Perception}\rightarrow\text{Reasoning}\rightarrow\text{Action}
\]

이를 기능별 모델의 조합으로 구현할 수 있지만, 강의안에서는 **Cosmos 3를 여러 모달리티와 작업을 공통 기반에서 다루는 접근**으로 소개했다.

다루는 모달리티: **Language, Image, Video, Audio, Action**.

강의안이 열거한 용도:

- Vision-Language 이해 및 언어 생성
- Text-to-Image / Image-to-Video / Audio-Visual Generation
- Policy 또는 World-Action Model
- Forward Dynamics / Inverse Dynamics

**주의:** “One model”을 모든 모달리티가 동일 Encoder, 동일 Head, 동일 파라미터 하나로 처리된다는 뜻으로 이해하면 안 된다. 강의안 p.25에는 **Reasoner, Generator, 모달리티별 Encoder와 Shared Multimodal Attention**이 표시되어 있다.

## 5.2 Reasoner / Generator를 간단히 구분 [WM p.25]

| 부분 | 역할 | 강의안에서 제시한 생성 방식 |
|---|---|---|
| **Reasoner** | 비전·언어 등을 처리하고 언어 출력 | Autoregressive sequence |
| **Generator** | 비디오·오디오·액션 등의 생성 | Diffusion/Flow 기반 iterative generation |

두 부분이 Multimodal Attention을 통해 연결된다. 교수님은 모달리티별 Attention의 상세 구현을 이 수업에서 깊게 다루지 않았다.

## 5.3 왜 Physical AI에서 활용하나? [WM p.24, p.26–27]

실제 로봇·자율주행 환경에서 대량의 학습 데이터를 모으는 것은 비용과 위험이 크다. 그래서 World Model을 활용해 가상의 관측과 Action 경험을 생성하려 한다.

강의안 p.27의 활용 방향은 세 가지로 정리된다.

| 활용 | 의미 |
|---|---|
| **Synthetic data generation** | 이미지·비디오 등을 미리 생성해 학습 데이터로 활용 |
| **Task-specific specialization** | 사전학습 모델을 특정 Policy 등에 맞게 Post-training |
| **Interactive training environment** | Agent Action에 따라 환경을 생성하는 가상 Rollout |

**헷갈리지 말 것:** *가상 환경에서 Agent를 학습할 수 있다*는 사실은 통합 모델만의 독점적 성질이 아니다. 통합 모델의 특징은 여러 이해·생성·행동 작업을 공통 기반에서 다루려는 설계 방향이다.

---

# 6. World State를 유지해야 하는 이유 [WM p.31–33]

## 6.1 돌아왔을 때 같은 세계가 있어야 한다

강의안의 게임형 예시는 카메라가 땅을 보다가 하늘로 향한 다음, 다시 땅으로 돌아오면 이전 지형이 바뀌어 버리는 문제를 보여준다.

이것은 가까운 두 프레임의 일관성을 넘어서 **가려졌거나 화면 밖에 있던 공간에 대한 장기적인 일관성**이 필요하다는 뜻이다.

## 6.2 World Denoiser → Camera/Projection → Pixel Denoiser [WM p.32]

```text
세계 자체의 공간 표현
   World Denoiser
        ↓
카메라 위치·방향에 따른 투영
   Camera Model + World Projection
        ↓
시점별 픽셀 화면 생성
   Pixel Denoiser
```

**강의 녹취록의 설명:** 블록으로 구성된 세계를 먼저 생성하고, 카메라 위치에 따라 그 세계의 보이는 부분을 투영·복원한다. 카메라가 움직여도 **참조하는 세계 표현은 동일**하므로, 지형의 일관성을 유지할 근거가 생긴다.

## 6.3 State-based Control / UniState [WM p.33]

강의안은 연구 중인 객체 상태 제어 사례를 보여준다. 사용자가 특정 물체를 옮기면 주변 객체가 피하거나 밀리고, 가림 관계가 유지되며, 시점을 바꿨다가 돌아와도 변경된 상태를 유지하는 것을 목표로 한다.

- 사용자가 불도저의 움직임을 지정하면 바위의 움직임은 생성모델이 예측하는 사례
- 자동차 위치를 변경하면 주변 차량이 반응하는 사례
- 물체를 가린 장애물의 앞뒤 관계를 유지하는 사례

**내 질문과 정리:** “이런 상호작용은 정답 물리 Loss가 명확하지 않은데 어떻게 학습할까?” → **제어하는 상태는 명시적 조건으로 제공하고, 그에 따른 주변 반응은 데이터에서 학습하도록 설계하는 접근**이 있다. 하지만 **실제 역학에 대한 정량적 정확성까지 입증했다는 의미는 아니다.**

---

# 7. RL에서는 세계의 무엇을 모델링해야 하나? [RL p.2–8]

World Models for RL 자료의 출발 질문:

> 카페 계산대의 **색깔**을 기억하는 것과, 계산대가 **어디 있는지** 기억하는 것 중 커피를 주문하는 데 중요한 것은?

모든 정보를 동일한 수준으로 기억할 필요는 없다. 강화학습의 목적은 완벽한 이미지 묘사가 아니라 **좋은 행동을 선택해 높은 보상을 얻는 것**이다.

야구 예시도 동일하다. 투수 모자의 색보다 공이 타격 지점에 **언제 도달하는지**가 중요할 수 있다.

\[
\boxed{\text{Good representation of the world}\;\Rightarrow\;\text{Powerful policy model}}
\]

이것은 *모든 세부 정보를 버려도 된다*는 뜻이 아니라, **정책의 의사결정에 유용한 정보가 표현에 포함되어야 한다**는 강조다.

---

# 8. Agent Model = V + M + C [RL p.9–16]

\[
\boxed{\text{Agent Model} = V\; (\text{Vision})+M\; (\text{Memory})+C\; (\text{Controller})}
\]

여기서는 다음을 **World Model**이라고 부른다.

\[
\boxed{\text{World Model}=V+M}
\]

Controller는 World Model과 구분되는 **Policy**이다.

## 8.1 Vision Model — 현재 관측 압축 [RL p.10]

\[
\boxed{z_t=V(o_t)}
\]

- \(o_t\): 현재 이미지 관측
- \(z_t\): VAE Encoder가 만든 compact latent

VAE Decoder는 \(z_t\)에서 이미지를 재구성하도록 학습할 수 있다. 그러나 Policy에 필요한 것은 보통 원본 이미지 전체가 아니라 작은 상태 표현이다.

## 8.2 Memory Model — 기억 갱신과 다음 Latent 예측 [RL p.12–13]

기억의 갱신:

\[
\boxed{h_{t+1}=f_\theta(h_t,z_t,a_t)}
\]

그리고 MDN-RNN은 다음 상태 Latent의 **확률분포**를 예측한다.

\[
\boxed{p_\theta(z_{t+1}\mid h_t,z_t,a_t)}
\]

표현 방식은 구현에 따라 \(h_{t+1}\)로 조건을 묶어 쓸 수도 있다. 핵심은 **현재 관측·Action·기억으로 확률적인 미래를 예측한다**는 점이다.

**내 첫 확인 질문:** “Memory Model은 \(z_t\)를 받아 \(z_{t+1}\)과 \(h_{t+1}\)을 만드는 거지?”

**정확히 정리한 이해:** Memory는 \(z_t\)만이 아니라 \(h_t,a_t\)도 사용한다. \(h_{t+1}\)은 갱신된 기억이고, 다음 \(z_{t+1}\)은 일반적으로 **값 하나를 곧바로 확정하기보다 분포를 예측한 뒤 샘플링**할 수 있다.

## 8.3 예측 \(\hat z_{t+1}\)과 실제 관측 \(z_{t+1}\)의 관계

실제 환경에서 다음 화면을 얻으면:

\[
z_{t+1}=V(o_{t+1})
\]

Memory Model에서 샘플링한 미래는:

\[
\hat z_{t+1}\sim p_\theta(z_{t+1}\mid h_t,z_t,a_t)
\]

| 값 | 어디서 얻나 | 용도 |
|---|---|---|
| \(z_{t+1}\) | 실제 다음 관측을 Vision Encoder에 통과 | Memory Model의 미래 예측 학습 기준 및 실제 환경 갱신 |
| \(\hat z_{t+1}\) | Memory Model의 예측 분포에서 샘플링 | 실제 관측이 없는 가상 Rollout의 다음 입력 |

**내 질문:** “둘은 무슨 관계인가?” → **같은 다음 상태에 대한 예측과 관측** 관계다.

**또 다른 질문:** “Action은 \(\hat z_{t+1}\)이 만드는가?” → **아니다. 현재 Action은 Controller가 현재 표현 \((z_t,h_t)\)를 바탕으로 만든다.** 다만 가상 Rollout에서는 생성한 \(\hat z_{t+1}\)이 다음 Action 결정의 입력으로 사용될 수 있다.

**내가 이해한 표현:** “추론에서는 \(\hat z_{t+1}\)을 다음 장면의 Ground Truth처럼 **취급**해 이어서 사용한다.” → 맞다. 여기서 **‘취급’**은 실제 정답이라는 뜻이 아니라, 실제 관측이 없는 다음 Step에 **관측값 대신 입력한다**는 의미다. 이 표현을 실제 Ground Truth라는 주장으로 바꿔 읽지 않는다.

## 8.4 MDN: 왜 하나의 값 대신 Gaussian Mixture인가? [RL p.13]

같은 상태·Action에서도 미래가 여러 방향으로 달라질 수 있다. 따라서 Memory Model은 여러 Gaussian의 혼합으로 미래 Latent의 확률분포를 표현한다.

\[
\boxed{p(z_{t+1}\mid\text{현재 상태})=\sum_{k=1}^{K}\pi_k\,\mathcal N(z_{t+1};\mu_k,\Sigma_k)}
\]

- \(K\): Gaussian 구성요소 개수 — **일반적인 MDN에서는 설계자가 미리 설정**
- \(\pi_k\): 구성요소 가중치, \(\sum_k\pi_k=1\)
- \(\mu_k,\Sigma_k\): 평균과 공분산, 입력 상태에 따라 모델이 예측

**내 질문 1:** “왼쪽·오른쪽만 있는 게 아닐 텐데, 몇 개의 분포를 혼합할지 자동으로 정하나?” → 기본 MDN에서는 **\(K\)를 미리 정하고**, 각 Gaussian의 파라미터와 가중치를 학습한다. 실제 분포의 Peak 개수가 \(K\)와 반드시 같지는 않다.

**내 질문 2:** “다섯 Gaussian 모두 정답에 대한 MSE로 학습하면 결국 모두 평균 쪽에 몰리지 않나?” → **그렇다. 그래서 MDN은 구성요소마다 별도 MSE를 주는 방식이 아니다.** 혼합된 **전체 분포가 실제 다음 Latent에 높은 Likelihood를 부여하도록** 학습하는 접근이다.

강의자료에서 가져갈 수준은 **여러 가능한 미래를 단일 평균값보다 유연하게 표현한다**는 것이다. Likelihood의 상세 수학적 유도는 이번 강의에서 설명을 깊게 요구한 범위가 아니다.

## 8.5 Controller — Action을 선택하는 Policy [RL p.15–16]

\[
\boxed{a_t=C_\phi(z_t,h_t)}
\]

강의안에서 Controller는 **단일 Linear Layer**로 소개된다. 제시된 파라미터 수:

| 구성요소 | 파라미터 수 |
|---|---:|
| VAE | 4,348,547 |
| MDN-RNN | 422,368 |
| Controller | 867 |

이 비교의 의미는 **비전 인식과 시간적 관계는 V·M이 복잡하게 학습하고, 좋은 표현이 준비되면 Controller 자체는 작아도 된다**는 것이다.

### 실제 환경 Rollout 순서

```text
관측 o_t
  └─ VAE Encoder → z_t
          └─ Controller(z_t, h_t) → Action a_t
                  └─ 실제 Environment 실행 → o_(t+1), reward
                          └─ Memory 갱신 → h_(t+1)
                                  └─ 다음 Step
```

실제 환경이 다음 관측을 제공한다면 **Memory가 예측한 \(\hat z_{t+1}\)을 매번 직접 사용할 필요는 없다.**

---

# 9. 왜 V만으로는 부족하고 M이 필요한가? [RL p.17]

강의안의 문구:

> **V is not enough, we need V+M. Prediction is crucial.**

현재 한 프레임에서 공이 중앙에 있다는 사실만으로는 공이 왼쪽으로 오는지 오른쪽으로 가는지 알기 어렵다. 과거 관측과 행동에 대한 기억이 있으면 움직임의 방향을 판단할 수 있다.

\[
a_t=C(z_t)\quad\text{(V-only)}
\]
\[
a_t=C(z_t,h_t)\quad\text{(V+M)}
\]

**중요:** Controller가 직접 \(\hat z_{t+1}\)을 받아야만 M을 활용하는 것은 아니다. 미래를 예측하도록 학습된 Memory의 Hidden State \(h_t\)를 사용한다는 데 의미가 있다.

강의안은 V-only와 V+M의 운전 결과를 비교하며, **현재 관측에 보이지 않는 움직임과 과거 정보를 표현하는 것이 정책에 도움을 준다**는 메시지를 전달한다.

---

# 10. Dreaming — 학습된 World Model에서 RL Rollout [RL p.19–21]

## 10.1 실제 Environment를 실행하지 않고 미래를 진행한다

**Dreaming:** World Model이 예측한 Latent를 다음 시점의 실제 관측처럼 **취급**하고, Controller와 Memory를 반복 실행한다.

\[
(z_t,h_t)\xrightarrow{C}a_t
\]
\[
(h_t,z_t,a_t)\xrightarrow{M}(h_{t+1},\hat z_{t+1})
\]
\[
(\hat z_{t+1},h_{t+1})\xrightarrow{C}a_{t+1}\rightarrow\cdots
\]

실제 환경에서는 Action에 따라 \(o_{t+1}\)을 받아야 하지만, Dreaming에서는 **학습된 전이 모델이 다음 Latent를 제공**한다. 따라서 매 Step마다 픽셀 이미지로 완전히 디코딩할 필요가 없다.

## 10.2 “내가 이해한 Dreaming”

카페에서 줄 선 사람들을 보고, 내가 줄을 서면 얼마나 기다릴지 실제로 줄 서지 않고도 예측할 수 있다. 그와 같이 Agent도 직접 행동하지 않고 **내부 World Model에서 가능한 미래를 진행**할 수 있다.

이것은 이미지를 생성해서 감상하는 것이 아니라 **Policy 학습용 가상 경험을 만든다**는 뜻이다.

## 10.3 VizDoom 예시

강의안은 적의 공격을 피하는 게임 환경을 통해 **World Model 내부에서 Controller를 학습**하는 사례를 보여준다.

- 실제 환경: 렌더링된 관측과 실제 보상으로 경험 수집
- Dreaming: 학습한 \(V+M\)의 Latent 상태 전이로 가상 경험 생성

**장점:** 실제 환경 렌더링과 실행 부담을 줄일 수 있어 학습을 빠르게 할 가능성이 있다. 단, 예측 오차가 누적될 수 있다.

---

# 11. Dreaming의 문제 — Cheating [RL p.22]

Controller는 높은 보상을 얻도록 학습되는데, 가상 환경이 실제 세계와 다르면 **World Model의 허점을 이용하는 Action**을 발견할 수 있다.

예를 들어 실제 게임에서는 공격을 맞아야 하는데 World Model이 특정 행동에서 공격을 잘못 예측한다면, Controller는 실제 환경에서는 실패할 행동을 가상 환경에서 반복할 수 있다.

\[
\text{가상 환경에서 높은 Return}\;\not\Rightarrow\;\text{실제 환경에서 높은 Return}
\]

**내가 이해한 핵심:** World Model의 오류는 단순히 미래 예측이 약간 틀리는 데서 그치지 않는다. **RL의 최적화 과정이 그 오류를 적극적으로 찾아 이용할 수 있다.**

이 현상은 Model Exploitation이라는 관점에서도 설명할 수 있다.

---

# 12. Temperature와 Nightmare Training [RL p.23–24]

MDN이 예측한 확률분포에서 다음 Latent를 샘플링할 때, **Temperature \(\tau\)**를 이용해 샘플링의 불확실성/다양성을 조절할 수 있다.

- 낮은 Temperature: 상대적으로 예측 가능한 상태를 더 자주 샘플링
- 높은 Temperature: 확률이 낮은 영역이나 다양한 결과를 더 자주 샘플링하도록 분포를 조절

**내 질문:** “이미 확률분포가 정해져 있는데, 원래 낮은 확률의 Latent를 더 많이 뽑을 수 있나? 분포를 평탄하게 만드는 건가?”

**확인한 이해:** 맞다. 분포의 폭이나 구성요소의 혼합 가중치를 **샘플링 시점에 변형**하면 된다. 예를 들어 단일 Gaussian은 표준편차에 온도를 곱해 더 넓은 분포에서 샘플링할 수 있다.

\[
z=\mu+\tau\sigma\epsilon,\qquad\epsilon\sim\mathcal N(0,I)
\]

위 식은 **분산을 조절하는 원리를 위한 단순 예시**다. 강의안 p.23에는 구체적인 MDN Temperature 변환 수식이 제시되지 않는다.

### Nightmare의 목적

Dreaming 환경에서 Controller가 특정 쉬운 패턴이나 모델 오류에 과적합하지 않도록 **더 불확실하고 어려운 미래**도 경험시키려는 것이다.

다만 Temperature를 높일수록 언제나 더 좋은 것은 아니다. 지나치게 큰 온도에서는 비현실적인 상태도 자주 나타날 수 있다.

---

# 13. 강의 마지막 결론 [RL p.25]

강의안의 Takeaways:

1. **Agent can be trained in its simulated world model.**
   - 실제 환경의 렌더링·상호작용 비용을 줄인다.
   - 정책 학습을 더 빠르게 할 수 있다.
2. **We want world models to model useful signals.**
   - 모든 시각적 세부사항보다 **Action 선택과 미래 예측에 유용한 상태 표현**이 중요할 수 있다.

이번 강의 전체를 다시 정리하면 다음과 같다.

```text
비디오 생성 기술
  ↓
Action-conditioned + Closed-loop
  ↓
Causal / Real-time / Unbounded Length
  ↓
물리적으로 그럴듯하고 공간적으로 일관된 World Model
  ↓
[활용 A] 합성 데이터·상호작용 환경
  ↓
[활용 B] RL의 V + M + C 구조
  ├─ V: 관측 이미지 → compact latent
  ├─ M: 기억 갱신 + 미래 latent 분포 예측
  └─ C: 상태 표현 → Action
  ↓
Dreaming: 예측 latent를 다음 관측처럼 이어 사용
  ↓
Model Exploitation / Cheating
  ↓
Temperature 등으로 가상 환경의 불확실성 조절
```

## 최종 한 문장

> **이번 강의의 World Model은 관측과 Action으로 변화하는 세계를 생성·예측하고, 그 세계를 지속적으로 상호작용 가능한 환경으로 사용하려는 모델이다. 강화학습에서는 세계의 모든 픽셀을 완벽하게 복원하기보다, 의사결정에 유용한 상태를 Vision·Memory로 표현하고 Controller를 가상 Rollout(Dreaming)에서 학습하는 데 활용할 수 있다.**

---

# 14. 빠른 복습을 위한 질문

아래 질문의 답을 설명할 수 있으면 강의의 주요 맥락을 기억한 것이다.

1. Action Sequence를 미리 입력하는 것과 Action을 실시간 입력하는 것은 왜 다른가? `[WM p.11–13]`
2. World Model에서 Causal / Real-time / Unbounded length를 모두 요구하는 이유는? `[WM p.13]`
3. Causal Attention이 있는데도 Training Condition과 Sampling Condition이 달라지는 이유는? `[WM p.16–17]`
4. World Model에서는 시각적 품질 외에 어떤 물리적·공간적 일관성을 기대하는가? `[WM p.21, 29–33]`
5. Cosmos 3의 “One model”은 어떤 의미에서 통합 모델인가? `[WM p.22–27]`
6. RL의 World Model = V+M, Agent = V+M+C라는 구분은 무엇을 뜻하나? `[RL p.9–16]`
7. 예측한 \(\hat z_{t+1}\)과 실제 관측에서 인코딩한 \(z_{t+1}\)은 어떻게 다르게 활용하는가? `[RL p.12–16]`
8. MDN이 다음 Latent를 값 하나가 아니라 여러 Gaussian의 혼합으로 표현하는 이유는? `[RL p.12–13]`
9. Dreaming에서는 왜 예측 Latent를 다음 관측처럼 **취급**하는가? `[RL p.19–21]`
10. World Model에서 Controller가 Cheating할 수 있는 이유와 Temperature를 조절하는 목적은? `[RL p.22–24]`

---

## 자료 범위 및 정확성 메모

- 논문이나 개별 프로젝트의 구현 세부가 강의안·녹취록에 나오지 않으면 **일반적인 이해를 위한 설명**으로만 다루었다.
- 특히 **MDN 학습의 상세한 Log-Likelihood 수학, Cosmos 3 내부의 세부 Attention 구현, UniState의 정확한 물리적 정합성 보장, Temperature의 특정 MDN 구현 수식**은 이 강의에서 충분히 전개되지 않았다. 이번 문서에서는 필요 이상의 수학적·구현상 세부사항을 강의 내용처럼 넣지 않았다.
- 독립적인 **인사이트 / 미해결·심화 개념** 문서는 사용자 요청에 따라 별도로 작성한다.
