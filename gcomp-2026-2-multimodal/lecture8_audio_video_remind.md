# 8강 — Audio-Video Models
## 장기 복습용 Remind Note

> **목적:** 강의자료를 다시 열지 않고도 강의의 전개, 핵심 아키텍처, 주요 수식, 실험 결과, 학습 도중의 질문과 결론을 복원하기 위한 노트.
>
> **기준:** `멀티모달및비디오 08 audio-video.pdf`(43쪽), `1102_audio-video.txt`(교수님 강의 녹취), 이번 강의의 학습 대화.
>
> **페이지:** `[p.N]`은 표지부터 세는 **PDF 실제 페이지**를 의미한다. 교수님이 가볍게 넘어간 아키텍처 세부사항은 원논문 구현인 것처럼 단정하지 않는다.
>
> **진행 순서:** **Syncphony**(Audio → Video, 시간 동기화) → **Guidance 복습** → **CycleSync** 평가 → **JamFlow**(Audio와 Motion 공동 생성).
>
> **개인 인사이트:** 사용자가 *이번 강의에서 명시적으로 신규 인사이트로 지정한 항목*은 별도 노트에 기록한다. 기존 1강의 `∂L/∂x` 인사이트를 다시 확인한 것은 아래 관련 문맥에도 포함한다.

---

# 0. 강의의 전체 문제 [p.1–3]

## 0.1 Audio-to-Video의 목표 [p.2]

**소리의 내용과 어울리는 영상**을 넘어, **소리가 발생하는 정확한 시간과 움직임의 시간**이 일치하도록 영상을 만드는 문제.

- 볼링: 공이 언제 핀에 부딪히는지, 소리가 앞당겨지거나 지연되면 생성된 충돌 타이밍도 변화해야 한다.
- 개 짖는 소리: 언제, 몇 번 짖는지 영상의 입 움직임과 맞아야 한다.
- 같은 초기 이미지 + 같은 텍스트라도 **Audio 타이밍이 다르면 출력 영상의 타이밍이 달라야 한다**.

교수님은 이 작업에 Text Prompt도 흔히 함께 제공된다고 설명했다. 이름이 `Audio-to-Video`라고 해서 반드시 Audio **하나만** 입력하는 것은 아니다.

## 0.2 기존 기법의 한계 [p.3]

- **Audio magnitude 기반 제어:** 큰 소리에 큰 움직임을 대응시키는 단순 가정이 틀릴 수 있다. 가령 물체가 책상에 *멈추며* 충돌할 때 큰 소리가 난다.
- **Audio → Text → Video:** 텍스트 전체에 의미를 요약할 수 있어도, 세밀한 Audio의 **타임라인**은 충분히 전달하지 못할 수 있다.
- **핵심 문제:** 오디오 신호의 복잡한 시간 구조와 비디오 움직임의 *fine-grained synchronization*.

---

# Part I. Syncphony — Audio-Conditioned Video Generation

# 1. 기본 구조 [p.4–5]

Syncphony는 **사전학습된 Video Diffusion Transformer(DiT)**를 기반으로 Audio Conditioning을 추가한다.

```text
이전 영상 latent ──────┐
현재 noisy video latent ├── Video Diffusion Transformer ──> 생성 video latent
텍스트 prompt ─────────┤               ↑
Audio waveform ─> Audio Encoder ─> Projector ─> Audio Cross-Attention
                                            (시간 정렬 RoPE)
```

- **Video Features = Query**
- **Audio Features = Key/Value**
- **시간 정렬된 RoPE**로 Audio–Video 사이의 시간 관계를 Attention Score에 반영한다.
- 강의안은 **Text가 전체 계층, Audio가 후반 계층에 들어가는 설계**를 소개하지만, 교수님은 이 배치를 깊게 외울 필요가 없다고 하셨다.
- 교수님은 사전학습된 Video Backbone에서 **앞부분을 Freeze하고 뒤쪽을 학습**하는 설명도 했다.
- 더 긴 영상을 생성할 때는 이전 생성 결과를 다음 생성 구간에 재사용하는 **AR 확장**을 언급했다.

## 1.1 Joint Self-Attention vs Audio Cross-Attention [p.4, 학습 질문]

**질문:** Syncphony 그림에서 `Joint Self-Attention`은 무엇인가?

- **Joint Self-Attention:** 기존 Video Backbone에서 영상·텍스트 표현이 공동으로 Attention하는 부분으로 이해할 수 있다.
- **Audio Cross-Attention:** 새 Audio Condition을 Video 쪽으로 전달하는 별도 경로.
- 주의: p.4 그림에는 Joint Attention에 들어가는 **정확한 토큰 배치와 Projection 연산이 상세하게 제시되지는 않는다**. 일반적 아키텍처 설명을 논문 구현 사실로 확대하지 않는다.

## 1.2 RoPE의 역할 [p.4, 녹취 약 10–17분]

Audio와 Video는 샘플링 해상도가 다르다. 교수님은 예시로 **25 FPS → 1프레임 0.04초**를 들고 Audio도 같은 물리적 시간 구간별로 대응시켜 인코딩한다고 설명했다.

- Video 0–0.04초 ↔ Audio 0–0.04초
- Video 0.04–0.08초 ↔ Audio 0.04–0.08초
- **같은 물리적 시간의 토큰에는 대응하는 RoPE 시간 위치를 부여**한다.

**질문:** “2초의 Video Token은 반드시 2초의 Audio Token만 보나? 다른 시점도 참조하면 되잖아?”

**답:** 동일 시점만 보도록 **하드 마스킹**하는 것이 아니다. Cross-Attention이 다른 시점 Audio도 참조할 수 있으며, **RoPE는 상대적 시간 관계를 계산에 제공**한다. 같은 시점에 반드시 가장 높은 Weight가 주어지는 것도 아니다.

**질문:** “RoPE는 Positional Embedding을 원래 Feature에 더하나?”

**답:** 단순 덧셈이 아니라, 위치에 따라 **Q와 K에 회전 변환**을 적용한다.

\[
q_i'=R(i)q_i,\qquad k_j'=R(j)k_j
\]

따라서 내적 \(q_i'^T k_j'\)에 상대적 위치 관계가 반영된다. 교수님도 회전 행렬의 상세 수학보다 **시간별 위치 정보를 부여한다**는 직관을 강조했다.

## 1.3 기본 생성 Loss만으로는 부족 [p.5]

Audio Condition과 시간 정보가 있어도 **Standard Diffusion / Flow Matching Loss만으로** 정밀한 Audio–Motion 동기화가 충분하지 않았다.

- Noise Prediction이면 \(\|\epsilon-\hat\epsilon\|^2\).
- Flow Matching이면 \(\|v-\hat v\|^2\).
- 원래 목표는 데이터를 잘 생성하는 것. **움직임의 정확한 시작·종료 시점**은 별도로 강조할 필요가 있다.

두 개선책 [p.6]:

1. **Training:** Motion-aware Loss
2. **Sampling:** Audio Sync Guidance

---

# 2. Motion-aware Loss [p.7–8]

## 2.1 문제와 관찰

움직임은 화면의 모든 위치·모든 순간에 균등하게 발생하지 않는다. **시공간적으로 국소화**되어 있다.

따라서 **움직임이 큰 영역의 생성 오차를 더 중요하게 학습**하도록 한다.

주의: “소리가 큰 곳 = 움직임이 많은 곳”이라는 뜻이 아니다. 교수님은 충돌 때 움직임이 멈추며 소리가 커질 수도 있다고 했다. 여기서는 **움직임 영역을 잘 생성할 필요가 있다**는 가정으로 Loss를 설계한다.

## 2.2 Motion 크기는 어떻게 추정하나?

**GT Video에서 인접 프레임의 Latent 차이**를 이용한다.

\[
m_l=z_l^{GT}-z_{l-1}^{GT}
\]

- \(|m_l|\)가 크면 해당 위치의 변화가 큼.
- 실제 수식에서는 원소별 곱 및 제곱을 통해 움직임의 크기가 클수록 추가 Loss가 커진다.

## 2.3 Loss 구조

\[
\mathcal L
=
\underbrace{\mathcal L_{\text{original}}}_{\text{전체 생성 품질}}
+
\lambda\sum_l
\left\|
(\hat v_l-v_l^{GT})
\odot
(z_l^{GT}-z_{l-1}^{GT})
\right\|_2^2
\]

- 앞 항: 전체 데이터의 원래 Denoising/Flow Matching 오차.
- 뒤 항: **Motion이 큰 위치의 오차에 추가 페널티**.
- \(\lambda\): 추가 항의 강도.

**질문:** “Motion이 큰 곳은 GT 영상에서 프레임 간 변화로 판단하고, Motion이 크면 Loss를 키운다는 거지?”

**답:** 맞다. 특히 **Audio의 진폭으로 Motion을 측정하는 것이 아니다**.

**왜 기존 항을 남기나?** 움직임이 0인 구간도 배경·정지 물체 등을 제대로 생성해야 하기 때문이다.

---

# 3. Audio Sync Guidance [p.9]

Motion-aware Loss 이후에도 작지만 중요한 오디오 단서가 제대로 반영되지 않을 수 있다.

Audio Sync Guidance(ASG)는 **추론 때 Audio의 효과를 강조하는 Guidance**다.

## 3.1 Full / Off-sync 두 예측

동일한 noisy latent \(x_t\)에 대해 다음을 계산한다.

- **Full Model:** Audio Cross-Attention을 포함하여 예측한 Velocity \(v_{\rm full}\).
- **Off-sync Model:** **Audio Cross-Attention Layer를 Skip**하여 예측한 Velocity \(v_{\rm off}\).

서로 완전히 별도로 학습된 모델 두 개가 아니다. *같은 학습 모델의 실행 경로를 달리한 것*이다.

\[
v_{\rm guided}
=
v_{\rm off}
+
w(v_{\rm full}-v_{\rm off})
\]

위 식의 \(w\)는 **Off-sync 기준으로 Conditional 차이를 얼마나 강조하는지**를 나타내는 계수다. 슬라이드와 강의 중 \(w\) 정의를 조금 다르게 두어 \(1+w\), \(1-w\) 형태가 바뀌기도 한다.

## 3.2 학습 중 Audio의 흔적은 남지 않나? [질문]

**질문:** “Audio Cross-Attention 출력으로 다른 층도 학습되었는데, Skip한다고 영향이 0이 되나?”

**답:**

- 학습된 Weight에는 Audio 관련 학습의 **흔적이 남아 있다**.
- 그러나 현재 입력 Audio가 해당 Cross-Attention으로 전달되는 **직접 Conditioning 경로는 제거**된다.
- 이전 생성 프레임 등 다른 경로에 남은 간접 영향까지 없어진다고는 할 수 없다.

따라서 이름 그대로 **Off-sync 출력**이지, 엄밀하게 모든 Audio 흔적이 사라진 Unconditional 분포라고 단정하는 것은 부정확하다.

---

# 4. 기존 Conditioning / Guidance 이론 복습 [p.10–22]

이 구간은 **1강 Flow Matching과 Diffusion의 Guidance 복습**이다. 교수님은 상세 수학 증명보다 핵심 관계를 이해하면 된다고 설명했다.

## 4.1 Conditioning [p.10–12]

Conditioning은 모델에 **어떤 데이터를 생성할 것인지** 알려준다.

예: \(y=\text{Husky}\) 또는 \(\text{Corgi}\).

조건에 따라 생성 분포와 Velocity Field가 달라진다.

\[
u_\theta(x_t,t,y)
\]

조건별로 별도의 모델을 반드시 학습할 필요는 없고, 하나의 모델에 조건을 함께 입력해 학습할 수 있다.

## 4.2 Guidance [p.13–14]

Guidance는 **샘플링 과정에서 조건의 영향력을 추가로 강화**한다.

| | Conditioning | Guidance |
|---|---|---|
| 핵심 | 조건을 입력으로 제공 | 생성 방향에서 조건을 더 강하게 반영 |
| 예 | Audio Cross-Attention | Audio Sync Guidance |

### Classifier Guidance

별도 Classifier의 확률 \(p_\phi(y\mid x_t,t)\)을 높이는 **입력 Gradient**를 생성 방향에 추가.

\[
g_t=\nabla_{x_t}\log p_\phi(y\mid x_t,t)
\]

이것은 이전 **1강에서 사용자가 지정했던 `∂L/∂x` 활용 인사이트**와 연결된다. 일반 Weight 업데이트 \(\partial L/\partial\theta\)와 달리 **생성 중 Latent를 바꾸는 방향**을 구한다.

### Classifier-Free Guidance (CFG)

별도 Classifier 없이 **Conditioned / Unconditioned 예측의 차이**를 활용한다.

\[
\tilde u_t=(1-w)u_t^{uncond}+w\,u_t^{cond}
\]

p.19는 Noise Prediction 기준으로 다음처럼 표현한다.

\[
\tilde\epsilon_\theta
=
(1+w)\epsilon_\theta(z_t,c)
-
w\epsilon_\theta(z_t)
\]

두 표기에서 \(w\)의 기준이 다른 것에 주의. 핵심은 **조건부–무조건부 차이를 증폭**하는 동일한 발상이다.

## 4.3 두 방식이 왜 연결될까? [p.18–20]

Bayes 정리:

\[
p(c\mid z)\propto\frac{p(z\mid c)}{p(z)}
\]

양변 로그를 취하고 \(z\)로 미분:

\[
\nabla_z\log p(c\mid z)
=
\nabla_z\log p(z\mid c)
-
\nabla_z\log p(z)
\]

- 좌변: Classifier Guidance에 사용하는 Gradient.
- 우변: Conditional Score와 Unconditional Score의 **차이**.

**사용자 질문:** “그러면 명시적인 \(p(c\mid z)\) Classifier를 학습하는 것과 CFG가 수학적으로 유사해진다는 뜻인가?”

**답:** 그렇다. 정확하게는 *분포의 Score 차이*가 Classifier Gradient와 연결된다는 식이다. 학습된 모델들의 근사 오차를 고려하면 두 방식의 실제 출력까지 완전히 동일하다는 뜻은 아니다.

## 4.4 구현 [p.21–22]

- 동일한 네트워크를 **조건이 있는 입력**과 **조건이 없는 입력**에 실행한다.
- 네트워크의 Weight는 **공유**한다.
- 통상적인 CFG에서는 학습 시 조건을 비우는 경우를 포함시켜 Unconditional 예측도 가능하게 한다.
- Syncphony의 ASG는 조건 텍스트를 비우는 대신 **Audio Cross-Attention을 Skip**하는 변형이다.

**복습의 최종 연결:**

`Conditioning → Conditional Output`, `Guidance → Conditional–Unconditional 차이를 확대`.

---

# 5. Syncphony 결과 및 평가 [p.23–31]

## 5.1 Ablation: Audio Sync Guidance [p.23]

비교 대상:

1. **Full Model**
2. **w/o ASG**: Guidance 없이 Audio Condition만 사용
3. **w/o Audio Layers**: Audio Cross-Attention 경로 제거

교수님이 재생한 예시에서는 Full Model이 두드리기 등의 **소리 발생 시점과 움직임을 더 잘 일치**시킨다. ASG가 없거나 Audio Layer가 없으면 해당 동기화가 나빠진 예시가 제시되었다.

정지 화면만으로 소리·움직임의 시간을 측정한 것은 아니다. 강의에서는 영상 재생과 함께 비교했다.

## 5.2 Ablation: Motion-aware Loss [p.24–25]

- Full Model: 소리가 끝나는 시점에 대응해 **입 움직임/볼 부풀기 등도 적절히 종료**.
- w/o Motion-aware Loss: **소리가 끝났는데 움직임이 남는** 결과 등의 예시.

## 5.3 기존 정량 지표의 한계 [p.25–26]

기존 동기화 지표로 평가하면, 사람 눈·귀로 확인한 동기화 개선이 제대로 나타나지 않았다.

- 기존 지표가 **그럴듯한 일반 움직임**에 높은 점수를 주면서
- 실제 중요한 **시간적 정렬**을 충분히 측정하지 못할 수 있다는 문제의식.

따라서 새로운 평가 방식이 필요했다.

# 6. CycleSync [p.27–28]

## 6.1 원리: A2V → V2A → 오디오 시간 비교

```text
원본 Audio
    │
    ▼
A2V 모델(Syncphony) ─────> 생성 Video
                              │
                              ▼
                      Pretrained V2A 모델
                              │
                              ▼
                         복원 Audio
                              │
                   원본 Audio와
              주요 Peak 발생 시점 비교
```

**목표:** 생성 영상 속 Motion이 원본 Audio의 시간적 구조를 다시 복원할 정도로 충분한 정보를 포함하는가?

- 원본과 복원한 Audio가 파형 자체까지 동일할 필요는 없다.
- **소리 발생 Peak의 시간적 대응**이 중요하다.
- V2A는 **기존 Pretrained 모델**을 사용한다. CycleSync 평가를 위해 두 생성 모델을 모두 새로 학습시키는 과정은 아니다.
- 주의: V2A의 복원 오류가 평가 오차로 전파될 수 있다.

## 6.2 사람 평가와의 상관 [p.28]

강의안의 Human Rating 상관계수:

| 지표 | 상관계수 |
|---|---:|
| **CycleSync** | **0.486** |
| AV-Align | 0.043 |
| RelSync | -0.023 |
| AlignSync | -0.625 |

**핵심 해석:** CycleSync가 표에 제시된 지표들 중 사람의 선호 평가와 가장 높은 양의 상관을 보였다. 다만 **0.486은 완벽한 일치를 의미하지 않는다.**

## 6.3 실제 생성 성능 비교 [p.29]

강의안은 AVSync15, TheGreatestHits 데이터셋을 사용해 FID·FVD와 동기화 지표를 평가한다.

TheGreatestHits의 일부 수치:

| 모델 | FID ↓ | FVD ↓ | CycleSync ↑ |
|---|---:|---:|---:|
| Pyramid Flow | 6.5 | 350.5 | 7.41 |
| Pyramid Flow (Fine-tuned) | 6.9 | 195.6 | 9.23 |
| **Syncphony** | **6.7** | **166.2** | **16.18** |

**주의:** FID는 이 예시에서 Syncphony가 가장 낮은 것이 아니다. 주요 개선 주장은 영상의 시간적 특성과 동기화 성능이다.

## 6.4 Syncphony의 최종 요약 [p.31]

- **Architecture:** Pretrained Video Backbone + Audio Cross-Attention + 시간 정렬 RoPE.
- **Training:** Motion-aware Loss (움직임 큰 영역의 오차 강조).
- **Sampling:** Audio Sync Guidance (Audio의 추가 효과 강조).
- **Evaluation:** CycleSync (Video → Audio 복원 후 시간 Peak 비교).

---

# Part II. JamFlow — Joint Audio and Motion Generation

# 7. Syncphony에서 JamFlow로 [p.32–33]

Syncphony는 **Audio를 조건으로 Video만** 생성한다.

JamFlow는 **Audio와 Motion 표현을 함께 생성**한다. 이름은 *Joint Audio and Motion Flow*.

```text
Flexible inputs
(Text / Reference Audio / Reference Motion)
                    │
                    ▼
     Joint Audio–Motion MM-DiT
             ┌──────┴──────┐
             ▼             ▼
        Audio 표현      Motion 표현
             │             │
             ▼             ▼
          Vocoder      얼굴 영상 렌더러
             │             │
             ▼             ▼
           음성          얼굴 영상
```

입력 모달리티 조합이 다를 수 있다.

- Text만 제공 → Audio 및 Motion 생성.
- Audio가 주어짐 → Motion 생성에 Audio를 조건으로 활용.
- Motion이 주어짐 → Audio 생성에 Motion을 조건으로 활용.

**핵심 차이:** JamFlow에서 Motion은 픽셀 단위 Video가 아니라 **입 주변의 Keypoint/움직임 표현**이다.

---

# 8. MM-DiT 기본 원리 [p.34]

기존 Text-to-Image MM-DiT 구조를 Audio + Motion에 응용했다.

- Text/Image(또는 Audio/Motion)를 **서로 다른 Branch**에서 표현한다.
- **Joint Attention**에서 한 번의 공동 Attention 연산에 참여할 수 있다.
- 공동 처리 이후 토큰을 모달리티별 경로로 넘길 수 있다.

**학습 질문:** “이것도 Conditioning인가? Text + Image/Frame → Video에서도 사용 가능?”

**답:** MM-DiT Joint Attention은 Conditioning을 구현하는 아키텍처로 사용할 수 있다. 또한 **Audio·Motion이 모두 생성 대상**인 경우처럼 공동 생성에 필요한 정보 교환에도 쓸 수 있다.

**Modulation의 역할 [질문]:**

- 그림의 `noise level token t`가 Modulation에 연결된다.
- 일반적인 DiT 계열의 AdaLN과 같이 **Denoising 단계에 따라 Hidden Feature를 Scale/Shift(및 Gate)로 조절**하는 개념.
- Joint Attention = 모달리티 간 정보 교환; Modulation = 현재 노이즈 단계에 따른 Feature 조절.
- 교수님은 해당 블록의 내부 수식을 깊게 설명하지 않았다.

---

# 9. JamFlow의 Selective Fusion [p.35–36]

## 9.1 기본 아키텍처

JamFlow 구조도는 **아래에서 위로** 읽는다.

```text
Motion 입력 표현         Audio + Text 입력 표현
      │                            │
      └──────── Joint Branch ─────┘
                   │
        모달리티별 분리된 처리
            /             \
      Motion Branch     Audio Branch
            │             │
        Motion Flow     Audio Flow
```

- **전체 계층의 일부(N/2): Joint Attention**.
- **나머지 일부(N/2): Motion/Audio 각각 독립적인 Branch**.
- 이러한 혼합을 **Selective Fusion**이라고 표현.
- 동기화에 필요한 공통 정보는 교환하면서 각 모달리티 고유의 표현 처리도 유지한다.

## 9.2 p.36의 'Joint Branch 이전' 그림: 확실한 것 / 확정할 수 없는 것

학습 중 사용자가 집중 질문한 부분.

**질문:** “각각 다른 Encoder로 동일 차원 공간에 매핑되는 건가? 세 줄의 입력 표현을 어떻게 합쳐서 최종 Sequence를 만드나?”

**확실한 내용:**

- Motion 쪽에는 입 움직임 표현, 일부 Mask된 표현, 기타 조건을 나타내는 토큰 그림이 있다.
- Audio 쪽에는 Audio 표현, Mask된 부분, Text 관련 조건을 나타내는 토큰 그림이 있다.
- 양쪽이 **Joint Attention을 수행할 수 있도록 호환되는 Feature 표현**이어야 한다.

**확정할 수 없는 내용:**

- 각 그림 요소가 Channel Concat인지, Token Concat인지, Addition인지, Projection 후 Fusion인지.
- 개별 Encoder/Linear Layer의 세부 구조와 정확한 Tensor Shape.

강의안 p.36과 교수님 설명만으로 이 입력을 특정 연산으로 결합한다고 **단정하면 안 된다**. 사용자는 이 세부 구현은 더 파고들지 않고 넘어가기로 했다.

---

# 10. Aligned RoPE [p.37]

Audio와 Motion은 Token 수와 시간 해상도가 달라도 **같은 실제 시간**을 나타낼 수 있다.

- 예: Motion 4개 토큰, Audio 8개 토큰으로 동일한 시간 구간을 나타냄.
- 무작정 순번 기반 Position을 쓰면 동일 시간에 대한 상대적 정렬이 깨질 수 있다.
- 실제 시간의 대응을 고려해 **Temporal Position을 정규화/정렬한 RoPE**를 적용한다.

**Syncphony와의 차이:**

- Syncphony: Audio Condition을 Video Cross-Attention에 정렬.
- JamFlow: 동시에 생성하는 Audio와 Motion의 Joint Attention에 정렬.

---

# 11. Asymmetric Attention Masks [p.38]

JamFlow는 모든 Token Pair의 Attention을 무조건 허용하지 않는다.

- **Motion:** 시간적으로 가까운 구간의 **Local Context**를 참조.
- **Audio:** 긴 발화의 정렬·문맥을 위해 **Global Context**를 참조.

또한 그림에는 **모달리티 사이의 시간 대응을 제한하는 Attention Mask 구조**가 제시되어 있다.

**Aligned RoPE와의 구분:**

- **RoPE:** 상대적 시간 위치를 알려줌. 참고할 수 있는 토큰을 강제로 차단하지 않음.
- **Mask:** Attention 가능한 토큰 쌍을 명시적으로 허용/차단.

교수님은 “로컬 Motion / 글로벌 Audio”가 왜 유용한지 예를 들어 설명했고, 모든 Mask 위치를 외울 필요까지 요구하지 않았다.

---

# 12. Inpainting 방식의 Joint Training [p.39]

## 12.1 Flexible Input이 가능한 이유

각 모달리티에서 일부 정보를 보이게 두고, 일부를 Mask해 **무엇을 조건으로 사용하고 무엇을 생성할지** 구분한다.

| Mask 설정(개념 예시) | 학습 과제 |
|---|---|
| Audio와 Motion 모두 생성 대상으로 설정 | Text → Audio + Motion |
| Motion만 생성 대상으로 설정 | Audio → Motion |
| Audio만 생성 대상으로 설정 | Motion → Audio |
| Audio 일부 구간 가림 | 알려진 Audio 구간을 참고한 누락 구간 생성 |
| Motion 일부 구간 가림 | 알려진 Motion 구간을 참고한 누락 구간 생성 |

이는 **Inpainting 방식의 조건부 생성**이다. 위 표는 이해를 돕기 위한 예시이며 모든 Mask 조합이 동일 확률로 학습된다는 뜻은 아니다.

## 12.2 Loss 구조

\[
\boxed{
\mathcal L=\mathcal L_{\mathrm{audio}}+\mathcal L_{\mathrm{motion}}
}
\]

둘 다 Flow Matching 기반의 예측 오차를 포함한다.

- 이미 알려진/조건으로 제공된 토큰은 **조건**.
- 생성 대상으로 Mask된 토큰은 **Flow/Velocity 예측의 학습 대상**.

**학습 질문:** “한 데이터에 대해 다양한 Mask를 적용해야 Flexible한 일반화 능력이 생기겠네?”

**답:** 맞는 방향. 동일 GT 데이터라도 서로 다른 Mask Pattern으로 다양한 조건부 생성 문제를 구성할 수 있다. 그러나 **모든 가능한 Mask 조합을 열거해야 하는 것은 아니고**, 필요한 입력 시나리오를 충분히 포함하도록 학습 Mask 분포를 설계하는 것이 중요하다.

---

# 13. Compact Motion Representation [p.40]

JamFlow는 Motion을 픽셀 단위 비디오로 직접 출력하지 않는다.

- 얼굴에서 추출한 **21개 Keypoint 중 입 움직임에 필요한 4개**를 사용.
- JamFlow의 생성 대상은 입 Keypoint의 시간적 움직임.
- **Pretrained Appearance/Motion 기반 Face Renderer**가 Keypoint와 인물 외형을 받아 실제 얼굴 영상을 만든다.
- Audio는 멜 스펙트로그램 등 음향 표현을 생성하고, 별도 **Vocoder**를 통해 파형으로 변환한다.

```text
JamFlow ──> Mouth Keypoints ──> Face Renderer ──> 얼굴 영상
        └─> Audio Representation ──> Vocoder ──> 음성 파형
```

**사용자 확인:** “Output은 Keypoint이고, 실제 영상으로 만드는 건 다른 모델을 사용한다는 거군.”

**답:** 맞다. 공동 생성 모델은 **동기화된 Motion/Audio 표현 생성**에 집중하고, 고차원 영상·소리의 렌더링은 특화된 별도 모듈에 맡긴다.

---

# 14. 시연과 종료 [p.41–43]

- p.41~42: JamFlow 생성 음성과 얼굴 움직임이 동기화되는 시연.
- p.43: 강의 종료.

시연 슬라이드 자체에서 특정 정량 점수나 표준 성공 기준을 추가로 제시하지는 않는다.

---

# 15. 8강의 두 논문을 한눈에 비교

| | **Syncphony** | **JamFlow** |
|---|---|---|
| 목표 | 입력 Audio에 정확히 맞는 Video 생성 | Audio와 Motion을 함께 생성하면서 동기화 |
| 입력 모달리티 | Audio + Text(+이전 Video 정보) | Text/Reference Audio/Reference Motion의 유연한 조합 |
| 생성 출력 | Video | Audio 표현 + Motion Keypoints |
| 멀티모달 결합 | Audio Cross-Attention | Joint Attention + 모달리티별 Branch |
| 시간 정렬 | Audio–Video RoPE | Aligned RoPE + Asymmetric Masks |
| 학습 포인트 | Motion-aware Loss | Masked Inpainting + Audio/Motion Flow Loss |
| 추론 포인트 | Audio Sync Guidance | 별도 Renderer/Vocoder로 최종 출력 변환 |
| 평가 포인트 | CycleSync | 강의에서는 음성·입 움직임 시연 중심 |

## 최종 Remind — 반드시 기억할 것

1. **Audio-to-Video에서 중요한 것은 의미 일치만이 아니라 정확한 시간 동기화**다.
2. **Syncphony:** Cross-Attention + Aligned RoPE로 Audio의 시간 정보를 반영한다.
3. **Motion-aware Loss:** GT 프레임 간 Latent 변화가 큰 곳의 생성 오차를 더 강조한다.
4. **Audio Sync Guidance:** Full/Off-sync 출력 차이를 CFG처럼 증폭한다.
5. **Conditioning ≠ Guidance:** 조건 제공과 조건 효과 강화는 구분한다.
6. **CFG의 수학적 연결:** \(\nabla\log p(c\mid z)=\nabla\log p(z\mid c)-\nabla\log p(z)\).
7. **CycleSync:** A2V 생성 → Pretrained V2A 복원 → 원본/복원 Audio의 Peak Timing 비교.
8. **JamFlow:** Audio와 Motion의 **공동 생성** 모델이며, Motion 출력은 영상 픽셀이 아닌 Keypoint.
9. **Selective Fusion:** 일부 Joint Attention + 일부 모달리티별 Branch.
10. **Aligned RoPE vs Mask:** 시간적 관계 *표현* vs 참조 범위 *제한*.
11. **Inpainting Learning:** 다양한 Mask를 통해 한 모델에서 다양한 조건부 생성 문제를 학습.
12. **실제 영상·음성 출력:** Keypoints → Face Renderer, Audio Representation → Vocoder.

---

**강의 종료 위치:** p.43, 8강 Audio-Video Models 완료.
