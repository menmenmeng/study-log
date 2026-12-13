# Lecture 5 — World Models for Physical AI
## 장기 복습용 Remind Note

> **목적:** 강의자료를 다시 읽지 않아도 강의 전개·핵심 수식·논문 간 차이·학습 중 제기한 질문과 결론을 복원하기 위한 노트.
>
> **기준 자료:** `멀티모달및비디오 physical ai.pdf` (37쪽), `1026_physical_ai.txt` (강의 녹취), 5강 관련 학습 대화.
>
> **페이지:** `[p.N]`은 PDF 표지부터 세는 실제 페이지 번호. **강의에서 설명한 내용**, **학습 중 보충해 논의한 내용**, **강의자료만으로 확정할 수 없는 내용**을 구분한다.
>
> **개인 인사이트:** 사용자가 명시적으로 지정한 활용 인사이트는 별도 파일 `lecture5_physical_ai_insights_unresolved.md`에 기록하며, 이 문서에는 맥락과 핵심 개념 위주로 정리한다.

---

# 0. 전체 문제의식 [p.1–4] — Video Model을 로봇 Policy로 활용할 수 있는가?

지난 강의의 World Models for RL은 환경의 상태를 압축해 표현하고 동역학을 예측하여 RL Agent의 Policy 학습을 돕는 구조였다.

- V (Vision): 관측 → 상태 표현 `z_t`.
- M (Memory): 상태와 Action으로부터 다음 상태 및 장기 문맥 모델링.
- C (Controller): 관측한 상태를 이용해 Action을 결정하는 별도 Policy.
- World Model은 **환경 모델** 역할이며, Policy는 별도로 학습/운용 가능.

이번 5강의 제목은 *World Models for Physical AI*. 강의안 p.3은 **General-purpose Agent — sequential decision making**과 **Video Model == Policy?**라는 질문을 제시한다. 두 연구를 다룬다.

1. **UniPi** — *Learning Universal Policies via Text-Guided Video Generation*: 영상으로 미래 행동 계획을 만든 뒤, **Inverse Dynamics Model(IDM)**으로 Action 변환.
2. **PhysWorld** — *Robot Learning from a Physical World Model*: 영상으로 **물리 시뮬레이터 환경과 목표 물체 움직임**을 구축하고 RL로 Policy 학습.

**학습 중 질문:** “World Models for RL은 환경 모델, Physical AI는 비디오로 Action까지 만드는 접근인가?”

**정리:** UniPi에 대해서는 정확한 비교이지만, **Physical AI는 더 넓은 응용 영역**이다. PhysWorld는 World Model을 환경/시뮬레이터 생성에 쓰므로 앞선 World Models for RL과도 맞닿는다. 두 강의가 상호 배타적인 모델 패러다임인 것은 아니다.

---

# Part I. UniPi — 미래 비디오를 행동 계획으로 쓰기

# 1. Video Model == Policy? [p.5–7]

## 1.1 핵심 답변

강의안 p.6: **“Yes, if we can extract control actions from a generated video.”**

```text
현재 관측 이미지 x₀ + 텍스트 목표 g
                 ↓
          Video Generator
       목표 달성 미래 영상 X̂
                 ↓
     Inverse Dynamics Model
      로봇 실행 Action â
                 ↓
           로봇 실행
```

영상은 미래 상태를 **시각적으로 계획**하는 표현이며, 수치 Action 명령이 직접 들어 있는 것은 아니다. IDM이 그 변화에 필요한 로봇 명령으로 변환한다.

## 1.2 기존 RL과의 차이

강의안 p.7의 비교:

| 일반적인 MDP/RL | UniPi의 지향점 (`Unified Predictive Decision Process`) |
|---|---|
| 환경별 State Interface 필요 | **Video**를 공통 상태/계획 표현으로 사용 |
| 목표별 Reward Function 설계 | 목표를 텍스트/영상 조건으로 제공하므로 **명시적 RL Reward 없이** 학습 가능 |
| 환경/로봇별 Dynamics Model 부담 | 재사용 가능한 Video Model + 적응 모듈 |

전통적인 RL Policy는 예상 누적 Reward가 높아지는 Action을 직접 선택하도록 학습할 수 있다.

\[
a_t\sim\pi_\theta(a\mid s_t)
\]

UniPi는 **목표를 이룬다고 볼 수 있는 미래 영상**을 만든 뒤 필요한 Action을 계산한다.

\[
\hat X_{1:H}\sim p_\theta(X_{1:H}\mid x_0,g),\qquad \hat a_t=f_\phi(\hat x_t,\hat x_{t+1})
\]

단순히 “현재에서 그럴듯한 미래”가 아니라 **텍스트 목표에 의해 조건화된 미래**라는 점이 중요하다.

**학습 중 질문:** “그럼 Reward 구조 자체가 없는 건가?”

**답:** UniPi의 핵심 Video Generation 및 IDM 학습은 일반적으로 데이터에 대한 생성/행동 회귀 목표를 사용하며, 이 구조에서 **RL Reward Function을 직접 설계하는 것이 필수는 아니다.** 평가에서 성공/실패를 기록하는 것은 Reward를 주어 Policy를 학습하는 것과 다르다.

**주의:** 모델이 성공 영상을 만든다고 해서 실제 물리 환경에서 그 행동이 가능하다는 보장은 없다.

---

# 2. Video Generation의 구성 [p.8–10]

UniPi 영상 생성 단계는 **First Frame Conditioning**과 **Hierarchical/Coarse-to-Fine Planning**을 포함한다.

## 2.1 First Frame Tiling — 장면 일관성 유지 [p.9]

초기 관측 `x₀`와 텍스트 목표 `g`가 주어진다. Video Diffusion이 미래 프레임을 생성할 때 첫 프레임을 **시간축으로 복제하여 모든 미래 프레임의 조건으로 제공**한다.

```text
첫 프레임:                 [F₀]
시간축 Tiling:             [F₀][F₀][F₀][F₀] ...
생성 대상(노이즈):         [ε₁][ε₂][ε₃][ε₄] ...
조건부 Video Generator →   [F̂₁][F̂₂][F̂₃][F̂₄] ...
```

목적: 로봇의 팔 색깔, 환경의 배치, 배경 물체 등이 행동 없이 임의로 바뀌는 **Trajectory/Scene Inconsistency**를 줄이는 것.

**학습 중 질문:** “미래 영상이 첫 프레임과 전혀 달라질 수 있는데 배제하는 설계 아닌가?”

**결론:** 어느 정도 생성 자유도를 제한하는 게 맞다. 그러나 **모든 변화를 막으려는 게 아니라 현재 환경과 모순되는 임의의 변화를 억제**한다. 로봇이 물체를 이동시키는 등 목표에 따른 변화는 필요하다. 매우 큰 환경 전환을 다뤄야 할 때 이 방식이 제약이 될 가능성은 별도로 고려해야 한다.

## 2.2 Conditioning은 Transformer 내부에서 어떻게 주는가? — 2강 복습과 연결

2강 Video Models p.21에서 공부한 대표 방식:

- **Token Concatenation**: Condition Tokens와 Noisy Video Tokens를 하나의 시퀀스로 구성하여 Attention.
- **Cross-Attention**: Video Tokens의 Query가 텍스트/이미지 Condition의 Key, Value를 참조.

일반적인 Conditional Diffusion/Flow Matching에서는 동일한 조건 `c`를 여러 Denoising Step에서 반복 참조한다.

\[
\hat v_k=v_\theta(x_{t_k},t_k,c),\quad c=\mathrm{Encoder}(I_0)
\]

Noise Latent `x_{t_k}`와 Noise Time `t_k`는 매 Step 달라지지만, 외부 조건이 고정되어 있다면 Condition은 동일하게 둘 수 있다. Condition Encoder를 매번 재실행해야 한다는 뜻은 아니다.

**주의:** UniPi 슬라이드 p.9만으로 Tiling된 Condition이 Transformer 내부에서 정확히 채널 축에 Concat되는지, 별도 Token으로 붙는지 등 **구체적인 Tensor 결합 방식은 확정할 수 없다**. 앞의 두 방식은 2강에서 배운 Conditioning 아키텍처의 일반적인 예시다.

## 2.3 Hierarchical Planning — Coarse-to-Fine [p.10]

처음부터 부드러운 고FPS 영상 전체를 만들지 않고, 멀리 떨어진 시점의 **Coarse 프레임**을 먼저 생성한 후, **Temporal Super-Resolution**으로 중간 프레임을 추가한다.

```text
Coarse: [F₀] -------- [F₈] -------- [F₁₆]
          ↓             ↓              ↓
Fine:   [F₀]---[F₄]---[F₈]---[F₁₂]---[F₁₆]
```

위 시간 인덱스는 개념 설명용이다. 실제 논문 구현의 데이터 샘플링과 구별한다.

**학습 중 질문:** “성긴 영상은 끊기는데, 일반적인 부드러운 비디오 생성 모델이 어떻게 그런 출력으로 학습되나?”

**결론:** 모델이 생성한 고FPS 영상에서 임의로 프레임을 버리는 것과 다르다. **처음부터 더 큰 시간 간격으로 샘플링한 실제 프레임 시퀀스를 학습 목표로 설정**할 수 있다. Coarse Model은 시간적으로 멀리 떨어진 상태 변화를 예측하도록, Temporal Super-Resolution은 중간 프레임을 채우도록 각각 학습된다.

두 모델의 학습 목표는 다르며, 추론할 때는 **Coarse Model의 출력이 Super-Resolution Model의 조건**이 된다.

---

# 3. Action Adaptation — Inverse Dynamics [p.11–12]

## 3.1 Forward vs Inverse Dynamics

| 모델 | 입력 | 출력 |
|---|---|---|
| Forward Dynamics | `(s_t, a_t)` | 다음 상태 `s_{t+1}` |
| **Inverse Dynamics (IDM)** | `(s_t, s_{t+1})` | 그 변화를 일으킬 Action `a_t` |

\[
\hat a_t=f_\phi(\hat x_t,\hat x_{t+1})
\]

Video Model은 로봇/물체의 미래 모습을 생성하지만 모터/관절 제어 명령을 직접 내놓지 않는다. IDM은 그 시각적 상태 변화를 로봇의 Action으로 회귀한다.

Action 표현의 예: End Effector 위치·회전 목표, 그리퍼 명령, 관절 목표각 등. **모델/로봇의 인터페이스에 따라 달라지므로 UniPi가 반드시 한 형식만 출력한다고 일반화하지 않는다.**

### 행동 계획과 Action의 차이

- **행동 계획:** 로봇 팔, End Effector, 물체의 *미래 상태 변화*를 영상으로 표현한 것.
- **Action:** 그 변화를 실행하기 위한 제어 인터페이스의 *수치 명령*.

## 3.2 왜 작은 per-task IDM인가?

슬라이드 p.11: `small model, per-task`.

하나의 범용 비디오 생성 능력을 활용하더라도, 작업이나 로봇마다 같은 영상 변화에 대응하는 실행 명령을 추정해야 한다. 따라서 작은 IDM을 추가로 학습한다.

**교수님 녹취에서의 추가 설명:** 실제로 **Task마다 별도 작은 모델을 두는 것은 범용 Policy라는 이상과 완전히 일치하지 않는 한계**라고 교수님이 직접 지적했다. 학습에는 **GT Action–Video Pair**가 필요하다. 이 제약이 뒤의 PhysWorld 도입으로 연결된다.

## 3.3 실제 실행은 한 번 계획하면 끝나는가? [p.12 + 녹취]

슬라이드에 나타나는 `H frames`는 **미래 일정 구간(Horizon)**을 의미한다. 전체 Task 완수 과정이 한 번의 비디오에 반드시 모두 들어 있어야 하는 것은 아니다.

**중요한 녹취 확인:** 교수님은 Action 실행 후 **실제 환경에서 다시 촬영한 관측을 다음 Initial Frame으로 사용하여 비디오 생성 → IDM → 실행을 반복한다**고 설명했다.

```text
관측 x₀ → 미래 H프레임 계획 → IDM → Action 실행
                                      ↓
새로운 실제 관측 x₁ ← 환경 변화 ←──────┘
      ↓
다시 미래 H프레임 계획 → IDM → 다음 Action 실행 → ...
```

이렇게 보면 UniPi가 한 작업의 모든 Action을 사전에 한꺼번에 확정하고 끝나는 **단 한 번의 Open-loop 실행만을 뜻하지는 않는다**. 계획 생성 단위와 로봇 실행·재관측 주기는 구현에 의존한다.

---

# 4. UniPi의 평가와 일반화 [p.13–18]

## 4.1 성공률 지표 [p.13]

**Task Completion Accuracy**: 최종적으로 작업 성공/실패를 판정한 비율.

강의안 p.13의 대표 결과(퍼센트, 평균값; ±는 표에서 생략):

| Model | Seen Place | Seen Relation | Novel Place | Novel Relation |
|---|---:|---:|---:|---:|
| State + Transformer BC | 19.4 | 8.2 | 11.9 | 3.7 |
| Image + Transformer BC | 9.4 | 11.9 | 9.7 | 7.3 |
| Image + TT | 17.4 | 12.8 | 13.2 | 9.1 |
| Diffuser | 9.0 | 11.2 | 12.5 | 9.6 |
| **UniPi** | **59.1** | **53.2** | **60.1** | **46.1** |

여기서 `Seen/Novel`은 학습 중 보았던 조합인지 여부이고, `Place/Relation`은 위치 지정과 공간 관계 중심 작업을 구분한다.

## 4.2 비교 모델이 무엇인가? — 대화 중 보충

- **State + Transformer BC:** 명시적 상태 벡터를 입력받아 전문가 Action을 직접 모방하는 Behavior Cloning.
- **Image + Transformer BC:** 카메라 이미지를 입력받아 전문가 Action을 직접 모방.
- **Image + TT:** 이미지 입력을 사용하는 Trajectory Transformer 계열 비교 방법. **강의자료는 이 비교 실험의 상세 구현을 제공하지 않는다.**
- **Diffuser:** 상태·행동 궤적을 Diffusion으로 모델링하는 계획 계열. 영상 생성과는 다른 출력 표현.

### Trajectory Transformer(TT)와 Transformer BC를 왜 구분하나?

**학습 중 질문:** “TT도 결국 Transformer BC처럼 Action을 순차 출력하지 않나?”

- BC: 주어진 관측에서 **Action**을 직접 학습 (`\pi(a_t|\text{history})`).
- TT: State, Action, Reward를 포함하는 **Trajectory Token Sequence**를 Autoregressive하게 모델링하며, 미래 후보 궤적을 생성하고 선택하는 Planning에 활용 가능.

**결론:** TT는 BC보다 **시퀀스 모델링 범위가 넓은 일반화된 표현**이다. “일반화”는 *처음 보는 환경에서 반드시 성능이 좋다*는 뜻은 아니다. TT가 전체 미래를 계획한다고 해도 내부 토큰 생성은 **순차적 AR**이다.

## 4.3 Combinatorial Generalization [p.14–16]

학습에 없었던 **목표·물체·공간 관계의 조합**도 처리하는 능력. 예: `orange block을 red block 왼쪽에`, `red block을 purple block 위에` 등 새로운 조합. 논문에서는 Novel Place / Novel Relation 성공률로 평가한다.

해석의 한계: 특정 평가 데이터/작업에서의 일반화 결과다. 모든 새로운 로봇·환경에 대한 성능 보장과는 다르다.

## 4.4 Real-world Transfer와 Pretraining [p.17–18]

강의안 p.17의 실제 환경 장면 예시:

- 바나나를 냄비/팬에 넣기
- 그릇 들어 올리기
- 당근을 도마 위에 놓기
- 세제를 싱크대에서 건조대로 옮기기

p.18: `Input Frame / Scratch / Pretrained`를 비교하여 **사전학습된 비디오 모델의 시각적 지식 재사용**이 생성에 도움을 준다는 주장.

**학습 중 질문:** “이미 실제 로봇 작업을 위한 모델인데 Real-world Transfer 이전에는 어디서 검증했나?”

- p.13~16의 조합적 작업 성공률은 **시뮬레이션 환경의 작업 수행 평가**.
- p.17~18의 Real-world Transfer는 **실제 환경 이미지/데이터를 기반으로 생성 영상 계획을 검증하는 실험**으로 설명되며, 해당 성공 지표를 **실제 로봇의 물리적 작업 성공률과 동일하게 간주하면 안 된다**.

## 4.5 생성 영상의 품질을 어떻게 정량화하나? — 학습 중 확장 논의

**FID (Fréchet Inception Distance)**

1. 실제 이미지 및 생성 이미지에서 Inception-v3 Feature 추출.
2. 각 집합의 Feature 평균과 공분산 추정.
3. Gaussian으로 근사한 두 Feature Distribution의 Fréchet Distance 계산.

\[
\operatorname{FID}=\|\mu_r-\mu_g\|_2^2+\mathrm{Tr}\left(\Sigma_r+\Sigma_g-2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}\right)
\]

1차원 Gaussian이면 `FID = (μr−μg)² + (σr−σg)²`. 단순히 분산으로 평균 차이를 스케일링하는 것이 아니라 **평균 차이 + 공분산 구조 차이**를 측정한다.

**FVD (Fréchet Video Distance)**

FID와 유사하나 개별 이미지 대신 동영상 전체에서 **시공간 특징**을 추출하는 모델(I3D 등)을 사용한다. 움직임과 시간 정보를 반영할 수 있지만 물리 법칙·Task Success를 직접 검증하지 않는다.

**CLIPScore**

이미지 Feature와 텍스트 Feature를 각각 CLIP Encoder로 추출하여 **Cosine Similarity**로 의미 일치도 측정. 대표적인 원래 정의는 `2.5 × max(0, cosine)`이며 표시 스케일은 구현마다 다를 수 있다. 물체가 등장하기만 해도 상대적으로 높은 점수가 나올 수 있으므로, 텍스트의 세밀한 관계가 충족됐다는 보장은 아니다.

**학습 중 질문:** “실제 분포를 대표할 만큼 생성 데이터를 충분히 많이 만들어야 하나?”

맞다. FID/FVD는 **데이터셋 단위 통계량**이므로 실제·생성 집합 모두 표본 수 및 다양성이 필요하다. 다만 샘플 수를 무조건 늘리기보다 샘플 수에 따른 점수 안정성과 반복 측정 편차를 확인한다. 통계량이 안정되었다고 분포가 정확하다는 보장은 없다.

**학습 중 질문:** “FID/FVD에 좋다고 볼 절대 Threshold가 있나?”

공통된 Threshold는 없다. **같은 데이터셋, Feature Extractor, 전처리, 영상 길이/샘플링 등 동일한 설정에서 Baseline과 상대 비교**하는 용도가 중요하다. FID/FVD는 Task Success, Action Preservation, Physical Validity를 자동으로 보장하지 않는다.

> 위 지표의 상세 계산 및 실무 평가 논의는 p.17–18을 공부하며 확장한 내용으로, **원래 강의안의 수식 설명과는 구분**한다. 사용자가 활용 인사이트로 명시한 지점은 별도 인사이트 문서에 정리한다.

---

# 5. UniPi 결론 [p.19]

강의안 문구:

- `video == a universal interface for action and observation`
- `text == a universal interface for task description`

여러 환경/로봇에 재사용 가능한 **영상 표현**과 **텍스트 목표 표현**을 공통 인터페이스로 삼고, 필요한 로봇 제어로의 변환은 IDM이 담당하게 하자는 제안이다.

**핵심 제약:** GT Action–Video Pairs를 확보해 IDM을 학습해야 하며, Task별 작은 IDM을 두는 부담이 남는다. 영상이 목표 달성을 표현할 수 있어도 실행 가능한 물리적 행동을 보장하지 않는다.

---

# Part II. PhysWorld — 생성 영상에서 물리 환경을 복원해 RL 학습

# 6. UniPi와 무엇이 다른가? [p.20–26]

## 6.1 VLM / VLA / Video Model [p.21]

예: “컵을 집어라.”

| 모델 | 주된 출력 | 예시 |
|---|---|---|
| VLM | 언어 | 컵이 어디 있는지 설명 |
| VLA | 로봇 Action | 그리퍼를 컵 쪽으로 이동시키는 명령 |
| Image-to-Video | 미래 프레임 | 컵을 집는 모습의 비디오 |

UniPi: `Video → IDM → Action`. 하지만 IDM을 학습하려면 **Action과 Video가 대응하는 정답 Pair**가 필요하다 [p.22].

PhysWorld: `Video → Physical Simulation → RL Policy`.

**학습 중 질문:** “PhysWorld도 Video Model로 미래 영상을 생성하는 데까지는 UniPi와 같고, 그 이후 3D Sim 환경으로 가는 건가?”

**답:** 맞다. 단순히 영상을 **Replay**하는 시뮬레이터가 아니라, 로봇이 영상의 예정 경로와 **다른 Action**을 실행해도 물리적으로 반응하는 **상호작용 가능한 환경**을 만드는 것이 목적이다.

## 6.2 왜 실제 로봇에서 직접 RL을 수행하지 않나? [p.23–25]

실제 로봇 RL은 시행착오가 길고 초기화/복구/장비 위험이 있다. 일반적인 Sim-based RL처럼 환경 안에서 충분히 학습한 뒤 실제 환경에 배포하는 방법을 취한다.

**교수님 요지:** PhysWorld가 제안하는 새로운 부분은 **일반적인 RL 자체보다는 시뮬레이션 환경을 영상으로부터 자동 구성하는 방법**이다.

## 6.3 `RL needs: environment, reward function` [p.26]

시뮬레이션에서 RL을 하려면:

\[
s_t\xrightarrow{\pi}a_t\xrightarrow{\text{Simulator}}(s_{t+1},r_t)
\]

- **Environment:** 복원한 Physical World Model이 공급.
- **Reward:** 생성 영상에서 추출한 **목표 물체의 상태/궤적을 RL 실행 결과가 추종**하도록 구성.

**주의할 용어 혼동:** p.26 오른쪽의 `reconstruction`은 교수님 녹취에서 **생성한 상태 변화를 RL이 따라가도록 만드는 Reward의 관점**으로 설명된다. 뒤 p.27~32의 **3D/4D Scene Reconstruction**과는 다른 문맥이다. “3D Reconstruction 자체가 Reward다”라는 뜻이 아니다.

---

# 7. PhysWorld 파이프라인 [p.27–30]

```text
초기 이미지 + 텍스트 작업 명령
               ↓
Text-Conditioned Video Generation
               ↓
생성 영상에서 4D Point Cloud Reconstruction
               ↓
Textured Mesh Generation
               ↓
Physical Scene Reconstruction
               ↓
Object-Centric RL in Physical World Model
               ↓
학습된 Policy를 실제 로봇에 배포
```

## 7.1 4D Point Cloud

Depth 등을 추정하여 픽셀을 3D 공간에 역투영하고, 여러 시간의 3D 구조를 결합해 **시간+3D = 4D 장면 정보**를 얻는 개념.

## 7.2 Textured Mesh

Point Cloud에서 물체별 표면 구조를 복원하고 텍스처를 입힌 Mesh를 만든다. 숟가락, 접시, 토마토, 바닥 등 객체의 형상을 재구성.

## 7.3 Physical Scene

Mesh를 물리 엔진에 투입할 수 있도록 배치하고 속성을 부여하여, 로봇이 임의의 Action을 시험할 수 있는 환경을 구성한다.

**학습 중 질문:** “여기부터는 사람이 만든 Sim과 다를 바 없고, AI가 환경을 만든 것뿐인가?”

**답:** RL 학습 구조 자체는 전통적인 Sim-based RL과 유사하다. PhysWorld의 핵심 기여는 **생성 비디오를 사용해 시뮬레이션에 필요한 장면·객체와 목표 움직임을 구성하는 파이프라인**이다. Video Model이 Physics Engine의 물리 법칙 자체를 만들어내는 것은 아니다.

---

# 8. 물리 시뮬레이션 가능하도록 보정 [p.31–32]

영상/Point Cloud/Mesh만으로는 질량, 중력 방향, 충돌 상태가 제대로 설정되지 않을 수 있다.

| 항목 | 슬라이드 내용 | 담당 및 의미 |
|---|---|---|
| **Physical Properties** | VLM으로 물체 범주별 Typical Mass 추정 | 이미지 속 토마토 등 물체의 질량을 VLM 추정값으로 설정. 실제 정답 질량은 아님 |
| **Gravity Alignment** | 지지 면의 법선 벡터가 월드의 위쪽과 일치하도록 회전 | 기하학적 좌표계 보정 |
| **Collision Optimization** | 물체 높이를 조정하여 바닥/배경과 초기 관통 감소 | 충돌/위치 기하 보정 |

**학습 중 질문:** “Gravity Alignment와 Collision Optimization은 VLM이 아니라면 누가 수행하나?”

**답:** 3D 장면 복원/물리 시뮬레이션 준비 단계의 **기하학적 알고리즘**이다. 예를 들어 지지 면 법선 `n`과 월드 위쪽 벡터 `u`가 같아지도록 회전 `R n = u`를 구한다. 슬라이드와 교수님 녹취는 세부 구현 알고리즘은 다루지 않는다.

---

# 9. Reward: 생성 영상의 물체 운동을 따라가도록 [p.33]

## 9.1 Object Tracking Reward

생성된 영상에서 추정한 **목표 물체 Pose**와 시뮬레이터에서 RL Agent가 실제로 움직인 **현재 물체 Pose**를 비교한다.

개념적 식:

\[
r_t^{trk}=w_{pos}\exp\left(-k_{pos}\|p_t^{obj}-\bar p_t\|_2^2\right)+w_{ori}\exp\left(-k_{ori}\|q_t^{obj}-\bar q_t\|_2^2\right)
\]

- `p_t^{obj}`: RL Agent의 Action 후 시뮬레이션에 존재하는 **물체의 현재 위치**.
- `\bar p_t`: 생성 영상에서 추출한 **목표 위치**.
- `q`: 물체 자세에 관한 항.
- `w`, `k`: 가중치와 민감도 계수.

물체를 목표 궤적과 유사하게 움직일수록 Reward가 커진다. 본문 수식은 슬라이드의 **개념을 읽기 쉽게 적은 표현**이며, 회전 표현에 따른 거리 정의는 별도 검토가 필요하다.

## 9.2 Grasp Reward

안정적 파지 유도를 위해 End Effector와 물체 사이 거리가 허용 범위를 넘으면 Penalty를 준다.

\[
r_t^{grasp}=-w_{grasp}\,\mathbf 1\left[\|p_t^{ee}-p_t^{obj}\|_2>\tau\right]
\]

**한계:** 위치 가까움만으로 파지력·접촉 안정성을 전부 판정하는 것은 아니다. 슬라이드는 보조 Reward의 목적을 설명한다.

## 9.3 생성된 목표 위치 vs Sim의 현재 위치

**학습 중 질문:** “생성 영상에서 토마토 위치를 추출해서 어떻게 RL Reward로 쓸까?”

1. **목표 궤적**: 비디오 생성 결과에서 **추정한** 토마토 Pose.
2. **현재 상태**: 시뮬레이터가 RL Action으로 계산한 토마토 Pose.
3. 두 Pose를 비교해 Tracking Reward 계산.

시뮬레이터의 현재 위치를 읽는 것과, 영상에서 목표 위치를 **정확히 추정하는 것**은 다른 문제다. **둘 중 하나가 부정확하면 Reward 자체가 잘못될 수 있다.**

---

# 10. Generator 품질이 PhysWorld 파이프라인에 미치는 영향 [p.34]

슬라이드: `Video generator should be better` / `usable == object poses are reliable`.

| Video Generator | Usable Videos |
|---|---:|
| Veo3 | 70% |
| Tesseract | 36% |
| CogVideoX1.5-5B | 4% |
| Cosmos-2B | 2% |

**Usable**은 일반적인 영상의 화질만을 뜻하지 않고, **생성 영상에서 물체 Pose를 안정적으로 추출할 수 있는가**에 관한 실험 기준이다. 위는 특정 벤치마크/설정 결과이며 서로 다른 크기의 모델 간 일반 성능 순위로 확대하면 안 된다. 교수님도 작은 Cosmos-2B를 비교한 공정성에 의문을 제기했다.

**학습 중 질문:** “목표 궤적이 잘못되면 4D Reconstruction과 Sim 자체도 실패하는 것 아닌가?”

- 토마토 순간이동 → 목표 궤적이 불연속 → 잘못된 Tracking Reward.
- 물체 외형이 프레임마다 바뀜 → 4D Reconstruction 및 Object Pose Estimation 불안정.
- 물체가 사라짐 → Object Tracking 실패 가능.
- 물체 형상은 유지되지만 움직임이 부자연스러움 → 일부 정적 3D 장면은 복원 가능하지만 목표 궤적은 여전히 잘못됐을 수 있음.

따라서 **3D 환경 복원 품질과 목표 궤적 품질은 서로 연결되지만 완전히 동일한 평가 항목은 아니다.** 영상에 심각한 오류가 있으면 복원→Sim→RL까지 오류가 전파될 수 있다.

**핵심 의미:** 눈으로 보기에 자연스러운 영상(FID/FVD 등)과 **물리적 3D 복원·물체 Pose 추적에 실제 활용 가능한 영상**은 구분해야 한다.

---

# 11. PhysWorld와 5강의 최종 결론 [p.35–37]

강의안 p.35의 결론:

1. **Generated video proposes object motion.** — 비디오 모델이 물체가 어떤 경로로 이동할지 제안.
2. **A reconstructed simulator supplies physical feedback.** — 재구성된 물리 환경이 실제 Action의 효과와 충돌·중력 등의 물리 결과를 제공.

p.36: `Video models == policy`.

정확히는 **Video Model 하나가 곧바로 관절 Action을 출력한다는 뜻은 아니다.** 비디오 생성 능력을 다음과 같이 Policy 획득으로 연결할 수 있다는 주장이다.

| | UniPi | PhysWorld |
|---|---|---|
| Video Model의 출력 | 목표 달성 미래 비디오 | 물체 목표 움직임을 제안하는 미래 비디오 |
| 다음 단계 | IDM | 4D Reconstruction → 물리 Scene 구성 |
| Action/Policy 확보 | 영상 → Action Regression | RL Agent가 물리 Sim에서 Action을 학습 |
| RL Reward | 기본 구조에서 명시적 Reward 설계 불필요 | 생성된 물체 궤적 추종 + Grasp 등 Reward |
| 구조적 제약 | GT Video–Action Pairs 및 Task별 IDM | 생성 영상·Pose 추정·3D Sim 속성 오차에 민감 |

### 이 강의에서 꼭 구분할 것

- **World Models for RL:** World Model은 환경 동역학/상태를 모델링해 RL에 활용하는 관점.
- **UniPi:** 목표 달성 영상을 **행동 계획**으로 쓰고 IDM에서 Action 추정.
- **PhysWorld:** 목표 달성 영상을 **시뮬레이션 환경 구성과 Tracking Reward의 목표 궤적**으로 사용해 RL로 Policy를 학습.
- UniPi와 PhysWorld 모두 **비디오 생성 → 로봇 행동**을 연결하지만, **전자는 역동역학 회귀, 후자는 물리 환경에서의 정책 최적화**가 핵심 차이다.

p.37은 다음 주 Quiz 2와 Audio-Video Models 안내이므로 기술적 설명은 p.36까지다.

---

# 12. 학습 중 질문을 통한 핵심 이해 점검

| 질문 | 정리된 결론 | 찾아볼 곳 |
|---|---|---|
| Physical AI가 World Models for RL과 완전히 다른가? | 아니다. Physical AI는 응용 영역이고 RL/Video Planning 모두 가능 | p.3–4 |
| UniPi도 Reward Function이 필요한가? | 생성 모델+IDM 데이터 기반 학습의 핵심 구조는 명시적 RL Reward 없이 가능 | p.6–7 |
| 행동 계획은 Action인가? | 영상 속 미래 상태 변화가 계획이며, Action은 이를 실행할 수치 명령 | p.11–12 |
| 첫 프레임을 모든 미래에 주면 변화가 제한되나? | 임의의 장면 붕괴를 막기 위한 의도적 제약; 목표에 따른 변화는 허용 | p.9 |
| Coarse Video는 어떻게 학습하나? | 원본 영상에서 성긴 시간 간격의 프레임을 학습 목표로 사용 | p.8–10 |
| Conditioning은 Denoising Step마다 반복되나? | 일반적인 Conditional Diffusion/Flow에서 동일 Condition을 각 Step에 제공 가능 | 2강 p.21 / 5강 p.9 |
| UniPi는 Task 전체를 생성한 뒤 한 번만 Action을 실행하나? | 교수님 녹취에는 H-Horizon 실행 후 **새 관측으로 다시 계획**하는 과정이 명시됨 | p.12 + 녹취 |
| TT가 BC와 다른 점은? | BC는 Action 예측 중심; TT는 State/Action/Reward 궤적 모델링 및 Planning | p.13 외부 보충 |
| Real-world Transfer 전의 성공률은? | 시뮬레이션의 Task Completion Accuracy | p.13–18 |
| FID/FVD는 어떤 비교인가? | 실제/생성 데이터셋 Feature 분포 비교. 낮을수록 유사. 절대 Threshold 없음 | p.18 관련 학습 확장 |
| PhysWorld의 RL은 새 알고리즘인가? | 기본적으로 Sim-based RL; 핵심은 생성 영상에서 Sim/Reward 구축 | p.23–33 |
| Gravity/Collision 보정은 VLM이 담당하나? | VLM은 일반적인 물리 속성 추정; 나머지는 기하학적 후처리 | p.31–32 |
| 생성된 영상의 물체 궤적이 틀리면? | Tracking Reward와 4D Reconstruction 양쪽이 잘못될 수 있음 | p.33–34 |

---

## 마지막 1분 복습

1. **5강 주제:** Video Model을 실제 행동/Policy에 연결하는 두 방법.
2. **UniPi:** 영상으로 목표 수행 계획 → **IDM으로 Action**. 초기 프레임 Tiling과 Coarse-to-Fine Video Generation 사용. 명시적 RL Reward 불필요하지만 Action–Video Pair 데이터 필요.
3. **PhysWorld:** 영상 → **4D Point Cloud → Mesh → Physical Sim** → RL 학습 → 실제 로봇. 영상의 물체 목표 궤적과 Sim의 물체 Pose를 비교하여 Reward 부여.
4. **공통 제약:** 생성 영상의 시각적 타당성만으로 물리적 실행 가능성을 보장하지 않음.
5. **평가 구분:** FID/FVD(분포), CLIPScore(텍스트 정렬), Object Pose Reliability(후속 작업 활용성), Task Success(최종 성과)는 서로 다른 질문에 답한다.

