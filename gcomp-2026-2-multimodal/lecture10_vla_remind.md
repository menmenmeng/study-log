# 10강 — Vision-Language-Action Models (VLA)
## 장기 복습용 Remind Note

> **자료:** `멀티모달및비디오 10 vla.pdf` (37쪽), `1116_vla.txt` (강의 녹취), 10강 학습 문답.
>
> **페이지:** `[p.N]`은 PDF 표지부터 센 실제 페이지 번호.
>
> **목적:** 강의 전개와 모델 구조, 학습·추론의 차이, 평가 결과, 문답에서 바로잡은 개념을 복원한다. 강의가 명시하지 않은 구현은 확정하지 않는다.
>
> **진행 순서:** Action Planning → OpenVLA → π₀ → WAM(Joint/IDM) → Fast-WAM → Embodied PT → ImageWAM → Discussion.

---

# 0. 강의의 문제와 모델 계보 [p.8–18, 24–25, 35]

**Action Planning 문제:** 현재 관측 영상과 작업 지시를 받고 로봇이 실행할 **Action Chunk**를 생성한다.

$$
(o_t,\;g)\longrightarrow A_t=(a_t,a_{t+1},\ldots,a_{t+H})
$$

- $o_t$: 현재 Observation. 카메라가 하나일 수도, 여러 시점일 수도 있다. Multi-view는 필수 조건이 아니다.
- $g$: 작업 지시. 예: `Fold shirt`, `Put eggplant in bowl`.
- $a_t$: 로봇 제어를 위한 Action. 관절/말단 이동 및 회전, Gripper 개폐 등; 로봇별 표현은 다르다.
- **Action Planner:** 목표·관측을 받아 Action을 결정하는 역할. 반드시 여러 Action을 출력한다는 뜻이 아니다. 이 강의에서는 주로 Action Chunk를 출력하는 Policy Model을 가리킨다.

| 접근 | Action을 얻는 방식 | 달라진 가정 |
|---|---|---|
| **OpenVLA** | VLM이 이산 Action Token 예측 | VLM 자체가 Action Planner가 될 수 있다. |
| **π₀** | VLM 조건 + Flow Matching Action Expert | Action은 별도 연속값 생성기로 출력한다. |
| **WAM Joint** | 미래 Video와 Action을 공동 생성 | 미래 시각적 변화의 모델링을 Action 생성과 결합한다. |
| **WAM IDM** | 미래 Video 생성 → 이를 조건으로 Action 생성 | 미래에 도달할 상태를 먼저 예측한다. |
| **Fast-WAM** | Video 생성 학습 유지; 추론은 현재 Observation의 KV만 사용 | 추론 시 미래 Video 생성은 생략할 수 있다. |
| **ImageWAM** | Video Backbone 대신 Image Editing Backbone | 전체 시간적 영상보다 목표 이미지 학습만으로도 충분할 수 있다. |

---

# Part I. Vision-Language-Action Models

# 1. OpenVLA — VLM을 Action Planner로 Fine-tuning [p.12]

**입력:** 카메라 이미지 + 자연어 지시. **출력:** 이산 Action Token → 연속 로봇 Action으로 변환.

```text
Image → DINOv2 + SigLIP → MLP Projector ─┐
                                         ├→ Llama 2 7B → Action Token → De-tokenizer → 7D Action
Instruction → Llama Tokenizer ───────────┘
```

- DINOv2·SigLIP은 시각 특징을 추출한다. Projector가 LLM 입력 공간에 맞춘다.
- Llama 2 7B를 자연어뿐 아니라 **Action Token을 예측하도록 Fine-tuning**한다.
- 연속 Action 값은 이산화된 토큰으로 표현해 예측하고, **Action De-tokenizer**로 다시 제어값을 복원한다.
- 그림의 7D Action은 위치/회전 변화 및 Gripper 동작을 나타낸다. 구체적인 제어 인터페이스를 모든 로봇에서 동일하게 사용한다는 뜻은 아니다.

**본질:** Next-token 예측을 Action에 적용한다. Action Token을 생성하는 모델과 Action 값을 복원하는 절차가 있다.

# 2. π₀ — VLM + Flow Matching Action Expert [p.13–16]

## 2.1 연속 Action Chunk의 생성 [p.13]

- 사전학습된 VLM: SigLIP + Gemma 계열. 이미지·지시문 처리.
- Action Expert: 별도의 Transformer Weight를 사용하는 Flow Matching 기반 Action Generator.
- Noisy Action Chunk에서 시작해 **여러 Flow Step 동안 연속 Action 값 전체를 갱신**한다.
- Action Step $t,t+1,\ldots,t+H$와 **Flow Denoising Step $s$**는 서로 다르다. 한 Flow Step은 다음 Action 하나를 생성하는 동작이 아니라 Action Chunk 전체의 추정값을 갱신하는 과정이다.

| | OpenVLA | π₀ |
|---|---|---|
| Action의 모델 출력 | 이산 Action Token ID | 연속 Action Chunk를 향한 Flow/Velocity 예측 |
| 생성 과정 | Autoregressive 토큰 예측 | 반복적 Flow Integration/Denoising |
| 내부 Transformer Token | 있음 | 있음. 단, Action Feature Token은 이산 Vocabulary Token과 같은 뜻이 아님 |

## 2.2 분리된 Weight, 공동 Attention [p.14–15]

**핵심 구분:** Action이 VLM을 참조하는 데 필요한 Query는 **Action의 Q**다. **VLM의 Q는 VLM 자기 Hidden State를 갱신하기 위해 존재**한다.

1. Image/Text → VLM Hidden Feature $H_v$.
2. Noisy Action → Action Expert Hidden Feature $H_a$.
3. 두 모듈은 **서로 다른 Q/K/V Projection Weight와 FFN Weight**를 사용한다.
4. Attention 연산에서는 두 모듈의 Q/K/V를 함께 처리할 수 있다. Q를 함께 배치하는 것은 두 Query를 의미상 혼합하거나 토큰을 1:1 대응시킨다는 뜻이 아니다.

Masked Attention을 역할별로 풀어 쓰면:

$$
H'_v = \operatorname{Attn}(Q_v,K_v,V_v)
$$

$$
H'_a = \operatorname{Attn}\bigl(Q_a,\,[K_v;K_a],\,[V_v;V_a]\bigr)
$$

| Query | VLM K/V | Action K/V |
|---|---|---|
| VLM | 허용 | **차단** |
| Action | **허용** | 허용 |

- Action Q는 Vision·Language K/V와 자신의 Action K/V를 조회한다.
- VLM Q는 Action K/V를 조회하지 않는다. Action의 Noise가 VLM의 Hidden State를 바꾸지 않는다.
- **Joint Attention = 모든 Weight 공유**가 아니다. 모달리티마다 독립 Parameter를 유지하고 Attention 계산에서 정보를 교환할 수 있다.
- 모달리티별 Token 개수는 일치할 필요가 없다. 같은 Attention 연산에 결합하려면 Head의 Q/K 특징 차원 등 연산 규격이 맞아야 한다.

## 2.3 VLM Prefix KV Cache [p.16]

- 동일 Action Chunk를 생성하는 여러 Flow Step 동안 Image·Text Prefix는 불변이다.
- VLM의 Layer별 K/V를 한 번 계산해 캐싱한다. Action Expert의 Hidden Feature 및 Q/K/V는 Flow Step에 따라 계속 바뀐다.
- Action Expert가 반복적으로 VLM K/V에 Attend하되, VLM 전체를 매번 재실행하지 않는다.
- 교수님은 Action Expert가 대략 10 Denoising Step을 사용할 수 있다고 예시를 들었다. 고정된 보편적 수치는 아니다.

**주의:** *DiT Forward 1회*, *Denoising Step 1회*, *KV Cache 생성*은 동일 개념이 아니다. Denoising은 Noisy Latent에 대한 모델 출력을 이용해 Latent를 갱신하는 절차까지 포함한다.

---

# Part II. World Action Models

# 3. WAM — 미래 Observation을 Action Planning에 결합 [p.17–23]

**연구 질문:** 현재 Observation만 입력하는 대신 **미래 Observation도 예측하면 Action 계획에 도움이 되는가?**

## 3.1 Joint Generation [p.19]

- 학습: Video와 Action을 공동 Denoising하도록 학습.
- 추론: Video와 Action을 공동 생성.
- 그림은 **Video DiT / Action DiT**를 분리해서 표시한다. 그림만으로 정확한 Token Concat 방식, Layer 간 정보 교환 빈도, Weight 공유 방식은 확정할 수 없다.

$$
(o_t,g)\longrightarrow (\hat{o}_{t+1:t+H},\;\hat{A}_t)
$$

**의도:** 예측 Action과 그에 따른 미래 시각적 변화가 공동 모델링되도록 한다.

## 3.2 IDM 방식: Video → Action [p.20–23]

- **학습 시에도** 미래 Video 예측 결과가 Action 생성의 Condition으로 사용된다. `Joint Training`은 *두 출력을 독립적으로 학습한다*는 뜻이 아니다.
- 추론: 현재 관측으로 미래 Video를 먼저 생성하고, 예측된 Video를 조건으로 해당 변화를 만들어낼 Action을 추정한다.
- Action을 생성한 뒤 그 Action을 다시 조건으로 다음 미래 Video를 예측한다. `Video → Action → Video → Action` 반복.

$$
\begin{aligned}
\hat{o}_{t+1:t+H}&\leftarrow\text{Video Model}(o_t,g)\\
\hat{A}_t&\leftarrow\text{Action Model}(o_t,\hat{o}_{t+1:t+H},g)
\end{aligned}
$$

- 강의 사례: **Causal World Modeling for Robot Control**.
- **UniPi와 연결:** UniPi도 목표 조건하에 미래 영상을 만들고 IDM으로 Action을 복원한다.
- **PhysWorld와 구분:** 생성 영상으로 물리적 세계를 재구성하고 그 환경에서 RL을 사용한다. 단순 Video → IDM과 다르다.

---

# Part III. Fast-WAM — Video Co-training과 Action-only Inference

# 4. Fast-WAM — Video Co-training, Action-only Inference [p.24–30]

## 4.1 문제 가설 [p.24–25]

**Video Generation이 도움 되는 이유는 추론 중 실제 미래 영상을 만들기 때문인가, 아니면 Video를 생성하도록 학습한 효과 때문인가?**

Fast-WAM은 Video 생성 능력을 학습하되 **추론에서는 미래 Video 생성 과정을 제거**한다.

## 4.2 학습 [p.26, 29]

- 초기 Observation $f_0$와 작업 지시를 Condition으로 사용.
- Video DiT: 미래 Frame $f_1,\ldots,f_H$의 Denoising 학습.
- Action DiT: Action Chunk의 Denoising 학습.
- **Attention Mask:** Action Token은 $f_0$의 K/V를 참조하지만 미래 Frame $f_1,\ldots,f_H$의 K/V는 참조하지 못한다.
- 미래 Video Token이 학습 중 존재해도, **Action의 시각적 조건은 처음부터 $f_0$로 제한**된다. 추론 시 미래 Frame을 제거해도 Action의 참조 대상은 동일하다.

| Query | 현재 Frame $f_0$ | 미래 Frame $f_{1:H}$ | Action |
|---|---|---|---|
| 현재 Frame | 허용 | 차단 | 차단 |
| 미래 Frame | 허용 | 허용 | 차단 |
| Action | **허용** | **차단** | 허용 |

> 이 표는 강의안 p.29의 허용·차단 관계를 요약한 것이다. 미래 Frame끼리의 세부 Mask는 실제 슬라이드 도식을 참고한다.

## 4.3 추론 [p.27–29; 녹취 21:08:54–21:14:09]

```text
현재 관측 f₀ ──→ Video DiT 단일 Forward ──→ Layer별 Video K/V Cache
                                                   │
Action Noise ──→ Action DiT 반복 Denoising ◀─────────┘
                       │
                  Action Chunk
```

- **현재 영상 $f_0$는 Ground Truth이며 Denoising 대상이 아니다.**
- **미래 Video의 Noisy Token 자체를 추론에 넣지 않는다.** Video DiT의 미래 Video Denoising을 1 Step만 실행하는 방식도 아니다.
- Video DiT는 현재 관측의 Feature를 처리하기 위한 **Single Forward**만 실행한다. 그때 생성되는 Layer별 K/V를 캐싱한다.
- Action DiT는 매 Denoising Step마다 변하는 Action Hidden Feature에서 **Action Q/K/V를 새로 계산**하고, 고정된 Video K/V를 재사용한다.
- 미래 영상의 명시적 생성 결과를 Action에 입력하는 것이 아니라 **Video Generation 학습을 거친 Backbone의 Feature를 Action에 제공**한다.
- **개념 경계:** 녹취 및 슬라이드는 `Single Forward + K/V Cache`를 확인하지만, 정확한 Timestep Embedding/개별 Layer 구현은 기술하지 않는다.

## 4.4 속도와 성능 [p.30–32]

- 강의안: 기존 WAM Joint/IDM 방식보다 Fast-WAM 추론 **약 4배 빠름**.
- LIBERO 평균 성공률:

| 설정 | 평균 성공률 |
|---|---:|
| Fast-WAM **without** Video Co-training | 93.5% |
| Fast-WAM (Action-only Inference) | **97.6%** |
| Fast-WAM-Joint | 98.5% |
| Fast-WAM-IDM | 98.0% |

**실험이 지지하는 주장:** Video Co-training이 없으면 97.6% → 93.5%로 성능이 떨어진다. 공동 학습의 이득이 크다. 추론에서 미래 영상을 직접 생성하는 변형들의 추가 이득은 이 실험에서 상대적으로 작다.

**실험이 확정하지 못한 주장:** 변형 모델의 차이가 오직 `더 깊은 Video Attention`에서 나온다는 인과적 설명. 교수님은 해당 해석을 뒷받침할 실험이 부족하다고 지적했다 [p.32, 녹취 21:15:30].

# 5. Embodied Pre-training 비교의 해석 [p.33–34]

**Embodied PT:** 사전학습 Video Backbone을 대규모 로봇 데이터로 추가 Pre-training하는 절차.

- LIBERO 평균: OpenVLA 76.5, π₀ 94.1, π₀.₅ 96.9, LingBot-VA 98.5, Motus 97.7, **Fast-WAM 97.6** (%).
- 표의 Fast-WAM은 Embodied PT **미사용**. 경쟁력 있는 결과지만 모든 모델보다 우수한 것은 아니다.
- RoboTwin 비교 역시 Embodied PT의 유무가 모델마다 다르다. **모델 구조·사전학습 데이터·평가 환경 차이를 섞어 단순 순위로 해석하면 안 된다.**
- 교수님 지적: **Fast-WAM 동일 아키텍처에 Embodied PT를 적용한 경우/안 한 경우의 직접 비교**가 있으면 효과를 더 명확하게 분리할 수 있다.
- 확인할 평가 조건: Pretraining 유무와 규모, 로봇 데이터 사용 조건, 실제 로봇 vs 시뮬레이션, 동일 벤치마크 설정과 재현 가능성.

---

# Part IV. ImageWAM — Video에서 Image Editing으로

# 6. ImageWAM — Video Generation 대신 Image Editing Prior [p.35–36]

**질문:** Action 학습에 전체 Video Sequence 예측이 필요한가? **작업 전/후 이미지의 변화**를 학습하는 것으로 충분한가?

- Video Backbone 대신 **Image Editing Backbone** 사용.
- 작업 지시 + 현재 이미지에서 **미래 목표 이미지**를 생성하는 과제로 Backbone을 학습한다.
- **Action Expert는 여전히 연속 Action Chunk를 학습·생성**한다. Image Editing Model이 Action 경로를 직접 산출하는 것이 아니다.
- 강의안 p.35 그림: LLM의 Text Hidden State, Image Editing Backbone, Action Expert; Backbone의 K/V 정보가 Action Expert에 전달된다.
- **정보 차이:** 목표 이미지 한 장에는 중간 행동 경로가 없다. 연속 Action의 경로 정보는 Action Expert의 로봇 행동 학습에서 얻어야 한다.
- 논문의 문제의식: Video Generation의 계산 비용, 잘못 생성된 중간 경로의 오류/불확실성이 Action을 방해할 수 있다. **이는 제안 동기이지 일반적으로 입증된 법칙은 아니다.**

**RoboTwin 2.0 평균 성공률 [p.36]**

| 모델 | Embodied PT | 평균 성공률 |
|---|---|---:|
| Fast-WAM | X | 91.83% |
| ImageWAM | X | **93.38%** |
| LingBot-VA | O | 92.20% |

- 동일 표의 Fast-WAM 대비 ImageWAM **+1.55%p**.
- 강의안 그림은 비교 대상 대비 Latency 약 **1/4**, FLOPs 약 **1/6**을 제시한다. 모든 작업·하드웨어에서 성립하는 일반 수치로 확대하지 않는다.
- 교수님 주의: 모델·사전학습·벤치마크 설정이 달라 일반적인 `Image > Video` 우위를 단정할 수 없다.

---

# Part V. Evaluation / Discussion

# 7. 최종 Discussion — 확인된 결과와 열린 질문 [p.37; 녹취 21:23–21:27]

**교수님이 동의한 부분**

- Video Generation **Co-training**은 Action 성능 개선에 기여한다. 실험에서 Test-time Imagination의 추가 이득은 제한적이었다.

**결론을 유보한 부분**

- 미래 Video를 생성하는 것과 생략하는 것의 차이가 *원래* 작은가? 현재 실험만으로는 모른다.
- 가설 ① 벤치마크 로봇 작업이 단순하다. ② Video Backbone이 아직 부정확하다. ③ Video–Action Joint Generation에 적합한 Architecture/Training/Inference가 덜 발전했다.

**교수님의 역방향 연구 질문**

- 현재 방향: `미래 Video Generation Objective → Action 학습 개선`.
- 역방향 가설: **`Action Prediction 등 추가 Objective → Video/World Model의 물리적 표현·생성 성능 개선`**.
- 단순 Inference Logic 변경보다 **공동으로 예측할 Target과 Training Objective 설계**가 생성 모델 개선에 기여할 수 있는지 검증하자는 제안. **아직 실증된 결과가 아님.**

---

---

# Remind Checklist

| 혼동하기 쉬운 표현 | 정확한 의미 |
|---|---|
| Action Planner = Action Chunk | Planner는 역할; Chunk는 출력 형식. |
| Joint Attention = 하나의 Weight | Query 역할·Weight 분리는 유지 가능. Attention 계산만 결합 가능. |
| Action Q가 VLM을 참조하는데 VLM Q는 왜 있나? | VLM Q는 **VLM 자체 Hidden State 갱신**에 사용. Action이 VLM을 조회하는 데 필요한 것은 Action Q와 VLM K/V. |
| π₀ Action Token = OpenVLA Action Token | π₀는 연속 Feature 기반 Flow; OpenVLA는 이산 Vocabulary Token 생성. |
| Video DiT Single Forward = Future Noise 1-Step Denoising | **다름.** Fast-WAM 추론은 현재 관측만 처리하고 미래 Noisy Video Token은 입력하지 않음. |
| Video K/V를 캐싱하면 모든 Q/K/V가 고정 | **아님.** Video K/V만 재사용. Action Q/K/V는 Denoising Step마다 갱신. |
| Video Generation 능력 활용 = 실제 미래 영상 사용 | Fast-WAM은 생성 **학습에서 얻은 Feature**를 사용. 미래 Video 예측 출력은 추론에 사용하지 않음. |
| Joint Training = 학습에서 Video·Action 완전히 병렬 독립 | **아님.** WAM-IDM은 학습 단계에서도 예측 미래 Video가 Action의 Condition. |
| ImageWAM이 목표 이미지로 Action을 직접 계산 | **아님.** Image Editing Backbone은 시각적 Prior 제공; Action Expert가 행동 학습. |
| 높은 성공률 = 아키텍처 우수성 입증 | Pretraining, 데이터셋, 실물/시뮬레이션 평가 조건을 통제해야 함. |

**학습 완료:** p.37 / 37.
