# Lecture 6 복습 노트: Value Function Approximation

> David Silver RL 강의 Lecture 6 기준. 용어와 순서는 강의록을 따른다.
> 이 문서는 "무엇을 배웠나"와 함께 "어디서 헷갈렸고, 어떻게 이해하니 풀렸나"를 남기기 위한 것이다.
> 표시 규칙: **[헷갈림]** = 실제로 질문했거나 막혔던 지점, **[교정]** = 처음 이해에서 고친 부분, **[비유]** = 이해에 도움 된 직관, **[내 해석]** = 내가 직접 말로 정리해서 맞다고 확인받은 것.

---

## 0. 한눈에 보는 위치

|  | 작은 문제 (표로 가능) | 큰 문제 (표 불가) |
|---|---|---|
| **Prediction** (주어진 π 평가) | Lecture 4 (MC, TD) | **Lecture 6** (4장) |
| **Control** (최적 π 찾기) | Lecture 5 (Sarsa, Q-learning) | **Lecture 6** (5~7장) |

Lecture 3~5는 전부 **tabular**(table lookup)였다. Lecture 6은 **알고리즘의 뼈대(MC, TD, Sarsa, Q-learning)는 그대로 두고, "표"를 "함수"로 바꾼** 강의다.
새로 생기는 건 세 가지다.

1. **일반화:** 파라미터 $\mathbf w$를 상태들이 공유하므로, 한 상태를 배우면 비슷한 상태도 같이 배워진다.
2. **불안정성:** 그 공유 때문에, TD(bootstrap) + off-policy와 만나면 발산할 수 있다.
3. **안정화 장치:** DQN의 experience replay와 target network, 선형일 때의 least squares.

> **[헷갈림] 지금까지의 문제는 모두 유한한 s, a였나?**
> 그렇다. DP는 모든 $s'$에 대해 $\sum$, 모든 $s$를 sweep했고, MC/TD의 $V(s)$는 "칸"이며, Q-learning의 $\max_{a'}$와 GLIE의 "모든 (s,a) 무한 방문"도 유한을 가정한다. MDP 정의는 연속으로도 확장되지만 **알고리즘과 수렴 증명**이 유한 가정이다.
> - 상태가 크거나 연속 → Lecture 6
> - 행동이 크거나 연속 → Lecture 6은 아직 행동 유한(그래서 DQN도 argmax 가능). 연속 행동은 Lecture 7(Policy Gradient).

---

## 1. 흐름 따라가기

### 1.1 왜 근사가 필요한가

- 백개먼 $10^{20}$, 바둑 $10^{170}$, 헬리콥터는 연속 상태.
- 문제 1: **메모리** (표를 못 저장)
- 문제 2: **학습 속도/일반화** (더 본질적). 표에서는 $s_1$에서 배운 것이 비슷한 $s_2$로 전혀 전달되지 않는다.

해법:

$$\hat v(s,\mathbf w)\approx v_\pi(s), \qquad \hat q(s,a,\mathbf w)\approx q_\pi(s,a)$$

**notation 이유**
- $\hat{\ }$ (hat): 추정치. Lecture 4~5의 대문자 $V$ 대신 쓴다. 이제 추정치가 "칸의 값"이 아니라 **파라미터로 결정되는 함수의 출력**이기 때문.
- $\mathbf w$ (굵은 글씨): 벡터(weight). 학습 = $\mathbf w$를 바꾸는 것.
- 인자에 $\mathbf w$를 쓰는 이유: 값이 $s$뿐 아니라 $\mathbf w$에도 의존함을 명시. $\mathbf w$를 바꾸면 **모든 상태의 값이 동시에** 바뀐다.

| | Table lookup | Function approximation |
|---|---|---|
| 학습 대상 | 각 칸 $V(s)$ | 파라미터 $\mathbf w$ |
| 파라미터 수 | 상태 수만큼 | 훨씬 적음 |
| 한 번 업데이트의 영향 | 그 칸 하나 | 비슷한 상태 전부 (일반화이자 불안정성의 원인) |

> FA = **Function Approximation**. 가치 함수를 근사하면 VFA (Value Function Approximation).

### 1.2 근사 함수의 세 가지 형태

1. $s \to \hat v(s,\mathbf w)$ : prediction용
2. $(s,a) \to \hat q(s,a,\mathbf w)$ : action in
3. $s \to \hat q(s,a_1,\mathbf w),\dots,\hat q(s,a_m,\mathbf w)$ : action out. argmax를 한 번에 구할 수 있음 → **DQN이 이 형태**.

미분 가능한 근사 함수(선형, 신경망)에 집중한다. 단서: RL 데이터는 **non-stationary, non-iid**이므로 이를 다룰 수 있는 방법이어야 한다.

### 1.3 Gradient Descent와 SGD

$$\Delta\mathbf w = -\tfrac12\alpha\nabla_{\mathbf w}J(\mathbf w)$$

- 마이너스: gradient 반대 방향(내리막).
- $\tfrac12$: 제곱을 미분할 때 나오는 2를 상쇄하는 계산 편의용.

목표 함수:

$$J(\mathbf w) = \mathbb E_\pi\left[\left(v_\pi(S) - \hat v(S,\mathbf w)\right)^2\right]$$

- $\mathbb E_\pi$: **π를 따를 때 상태가 등장하는 분포**로 가중한 평균. 파라미터가 공유되어 모든 상태를 완벽히 맞출 수 없으니, "자주 가는 상태를 더 잘 맞추자"는 우선순위.

미분하면

$$\Delta\mathbf w = \alpha\,\mathbb E_\pi\left[(v_\pi(S) - \hat v(S,\mathbf w))\nabla_{\mathbf w}\hat v(S,\mathbf w)\right]$$

SGD는 $\mathbb E$를 샘플 하나로 대체 (기댓값으로는 full gradient와 같음):

$$\Delta\mathbf w = \alpha\,(v_\pi(S) - \hat v(S,\mathbf w))\nabla_{\mathbf w}\hat v(S,\mathbf w)$$

- $(v_\pi - \hat v)$: **얼마나 틀렸나** (스칼라)
- $\nabla_{\mathbf w}\hat v$: **어느 파라미터가 책임이 있나** (벡터)

| | 업데이트 |
|---|---|
| Table (Lecture 4) | $V(S) \leftarrow V(S) + \alpha(\text{target} - V(S))$ |
| FA (Lecture 6) | $\mathbf w \leftarrow \mathbf w + \alpha(\text{target} - \hat v(S,\mathbf w))\nabla_{\mathbf w}\hat v(S,\mathbf w)$ |

> **[헷갈림] 이 update 식이 일반 딥러닝 update와 어떻게 같은가?**
> 딥러닝: $L = \tfrac12(y - f(x;\mathbf w))^2$, $\mathbf w \leftarrow \mathbf w - \alpha\nabla L$.
> chain rule: $\nabla_{\mathbf w}L = \frac{\partial L}{\partial f}\cdot\frac{\partial f}{\partial\mathbf w} = -(y-f)\nabla_{\mathbf w}f$
> 대입하면 $\mathbf w \leftarrow \mathbf w + \alpha(y - f)\nabla_{\mathbf w}f$. **RL 식은 $y$ 자리에 target을 넣은 MSE 회귀**다.
>
> | 딥러닝 | RL |
> |---|---|
> | $x$ | $S$ |
> | $f(x;\mathbf w)$ | $\hat v(S,\mathbf w)$ |
> | $y$ | target |
> | backprop이 계산하는 $\nabla f$ | $\nabla\hat v$ |
>
> PyTorch로는 `loss = 0.5*(target - v_net(s))**2; loss.backward(); optimizer.step()` 그 자체.

> **[헷갈림] $dL/dw$를 $f$와 $df/dw$로 쪼개는 게 원래도 이랬나?**
> 원래도 항상 이랬다. $\mathbf w \to f \to L$로 연결되어 있으니 chain rule. backprop이 하는 일이 정확히 이것: 끝에서 $\partial L/\partial f = -(y-f)$ (MSE면 오차 그 자체)를 구하고, 층을 거꾸로 타며 $\partial f/\partial\mathbf w$와 곱한다. 평소엔 프레임워크가 해 줘서 식으로 볼 일이 없었을 뿐. 강의록은 "오차 자리에 어떤 target이 들어가는지"를 보이려고 일부러 펼쳐 쓴다.
> 예: $f = wx$, $x=2$, $y=10$, $w=3$ → 오차 4, $\nabla_w f = 2$, $w \leftarrow 3 + \alpha\cdot 4\cdot 2$.

### 1.4 Linear Function Approximation

feature vector: $\mathbf x(S) = (x_1(S),\dots,x_n(S))^\top$. 상태를 사람이 정한 규칙으로 $n$개의 숫자로 요약한 것 (신경망은 이걸 스스로 학습, 선형은 사람이 설계).

$$\hat v(S,\mathbf w) = \mathbf x(S)^\top\mathbf w = \sum_j x_j(S)w_j$$

- $J(\mathbf w)$가 2차 함수(그릇 모양) → local optimum 없음 → SGD가 global optimum으로 수렴.
- $\nabla_{\mathbf w}\hat v = \mathbf x(S)$ 이므로

$$\Delta\mathbf w = \alpha(v_\pi(S) - \hat v(S,\mathbf w))\,\mathbf x(S)$$

> **Update = step-size × prediction error × feature value**

**Table lookup은 선형 FA의 특수한 경우:** $\mathbf x^{\text{table}}(S) = (\mathbf 1(S=s_1),\dots,\mathbf 1(S=s_n))^\top$ (one-hot). 그러면 $\hat v(s_i) = w_i$, 즉 **$w_i$가 곧 표의 칸**이고 업데이트도 Lecture 4와 완전히 같다.

> **[예시 데이터로 확인]** 상태 A, B(A와 비슷), C(먼 상황). $\alpha = 0.25$, $\mathbf w = 0$에서 시작, A 방문 target 10.
>
> **One-hot** (A=(1,0,0), B=(0,1,0), C=(0,0,1)): 오차 10 → $\Delta\mathbf w = (2.5, 0, 0)$ → A=2.5, B=0, C=0. **A만 바뀜. 일반화 0.**
>
> **일반 feature** ($x_1$=목표에 가까운 정도, $x_2$=bias 1; A=(1.0,1), B=(0.8,1), C=(0,1)): $\Delta\mathbf w = (2.5, 2.5)$ → A=5.0, **B=4.5, C=2.5**. A만 방문했는데 비슷한 B가 많이, C가 조금 올라감 = **일반화**.
>
> 이어서 C 방문 target 0: 오차 −2.5 → $\Delta\mathbf w = (0, -0.625)$ → **A=4.375, B=3.875**, C=1.875. C를 고쳤더니 A, B도 내려감 = **간섭**. bias feature를 공유하기 때문. 이 "한 곳을 고치면 다른 곳이 흔들린다"가 발산 문제의 출발점.
>
> 업데이트 식은 두 경우 모두 "α × 오차 × feature 값". 차이는 **feature를 어떻게 잡았느냐**뿐.

**[비유]** table = 학생마다 따로 쓰는 성적표. 선형 FA = "공부 시간, 출석률" 같은 공통 항목으로 성적을 예측하는 공식. 처음 보는 학생도 예측할 수 있지만 모두를 정확히 맞출 순 없다.

### 1.5 Incremental Prediction: 정답 자리에 target을 넣는다

| 방법 | $v_\pi(S_t)$ 대신 | 성질 |
|---|---|---|
| MC | $G_t$ | unbiased, noisy. 데이터 $\langle S_t, G_t\rangle$ = **진짜 지도학습**. 선형 → global, 비선형도 local optimum 수렴 |
| TD(0) | $R_{t+1} + \gamma\hat v(S_{t+1},\mathbf w)$ | biased. 정답 칸에 $\mathbf w$가 들어 있음 = **움직이는 과녁**. 선형 TD(0)는 global optimum **근처**로 수렴 |
| TD(λ) | $G_t^\lambda$ | 둘 사이 |

**Semi-gradient:** TD target 속 $\hat v(S_{t+1},\mathbf w)$도 $\mathbf w$의 함수지만 **미분하지 않고 상수 취급**한다 (PyTorch의 `.detach()`). 미래 쪽($R_{t+1}$을 본 쪽)이 더 많은 정보를 가지므로, 미래를 고정하고 현재를 거기 맞추는 게 TD의 의도. 대가는 이론적 보장이 약해지는 것.

**TD(λ) backward view (선형):**
$$\delta_t = R_{t+1} + \gamma\hat v(S_{t+1},\mathbf w) - \hat v(S_t,\mathbf w),\quad E_t = \gamma\lambda E_{t-1} + \mathbf x(S_t),\quad \Delta\mathbf w = \alpha\delta_t E_t$$
Lecture 4의 $\mathbf 1(S_t = s)$가 $\mathbf x(S_t)$로 바뀜 → trace가 **상태 단위에서 feature 단위로**. Lecture 4의 trace는 one-hot feature를 쓴 특수한 경우.

> **[내 해석] "$y - f(x)$의 제곱을 미분한 것을 Δw로 만든 것이고, 그 $y$ 자리가 MC, TD, TD(λ)에서 어떤 모양이 되는지 보여 주는 것"** → 정확하다.
>
> **[헷갈림] 개념적으로만 이해하고 넘어가도 되나?** → 된다. 꼭 가져갈 세 가지:
> 1. 업데이트 = α × (target − 예측) × ∇v̂. 바뀌는 건 target뿐.
> 2. MC target은 $\mathbf w$와 무관(지도학습), TD target은 $\mathbf w$에 의존(움직이는 정답, semi-gradient).
> 3. 2번 때문에 TD 계열이 발산할 수 있고, DQN이 target network를 쓴다.
> TD(λ) trace 식 같은 세부는 외우지 않아도 된다.

### 1.6 Incremental Control

GPI 그대로: 평가($\hat q \approx q_\pi$, 근사적으로) + 개선(ε-greedy). 정확한 $q_*$가 아니라 **$q_*$ 근처**로 간다. V가 아니라 Q인 이유는 Lecture 5와 같다(모델 없이 argmax).

$$\Delta\mathbf w = \alpha(\text{target} - \hat q(S,A,\mathbf w))\nabla_{\mathbf w}\hat q(S,A,\mathbf w), \qquad \text{선형: } \hat q = \mathbf x(S,A)^\top\mathbf w$$

- MC: $G_t$
- Sarsa: $R_{t+1} + \gamma\hat q(S_{t+1},A_{t+1},\mathbf w)$ (on-policy)
- Q-learning: $R_{t+1} + \gamma\max_{a'}\hat q(S_{t+1},a',\mathbf w)$ (off-policy)

**Lecture 5 연결:** Q-learning의 behaviour μ = ε-greedy, target π = **현재 $\hat q$에 대한 greedy** (정답 $q_*$의 최적 정책이 아님). 반복하며 $q_*$에 다가간다.

> **[헷갈림] Control이 정확히 뭔가?**
> Prediction = "이 정책 π를 따르면 얼마나 좋은가?" (입력 π → 출력 $v_\pi$, $q_\pi$, 즉 채점).
> Control = "어떻게 행동해야 가장 좋은가?" (출력 $\pi_*$, 즉 최적 정책 찾기). 제어공학에서 온 말.
> Control은 prediction을 부품으로 쓴다(GPI). Lecture 6의 1.5가 prediction, 1.6~1.9가 control. 수렴표가 둘로 나뉜 이유.

### 1.7 수렴표

**Prediction** (✓ 수렴, ✗ 발산 가능)

| | 알고리즘 | Table | Linear | Non-linear |
|---|---|---|---|---|
| On-policy | MC | ✓ | ✓ | ✓ |
| | TD(0) | ✓ | ✓ | ✗ |
| | TD(λ) | ✓ | ✓ | ✗ |
| | Gradient TD | ✓ | ✓ | ✓ |
| Off-policy | MC | ✓ | ✓ | ✓ |
| | TD(0) | ✓ | ✗ | ✗ |
| | TD(λ) | ✓ | ✗ | ✗ |
| | Gradient TD | ✓ | ✓ | ✓ |

**Control** ((✓) = 최적 근처에서 떨림)

| 알고리즘 | Table | Linear | Non-linear |
|---|---|---|---|
| MC Control | ✓ | (✓) | ✗ |
| Sarsa | ✓ | (✓) | ✗ |
| Q-learning | ✓ | ✗ | ✗ |
| Gradient Q-learning | ✓ | ✓ | ✗ |
| LSPI | ✓ | (✓) | - |

**읽는 법**
- MC는 전부 ✓: target이 $\mathbf w$와 무관 = 지도학습.
- Table은 전부 ✓: one-hot이라 한 상태의 업데이트가 다른 상태를 망칠 수 없음.
- **✗는 전부 TD 계열.** bootstrap + 일반화가 만나면 문제.
- Off-policy가 되면 linear에서도 ✗.
- Gradient TD: semi-gradient 대신 (projected Bellman error의) **진짜 gradient**를 따라가 보장을 회복. 세부 유도는 범위 밖.
- (✓) 떨림의 이유: $\mathbf w$가 조금 바뀌면 argmax 행동이 확 바뀜 → 정책·데이터 분포가 바뀜 → 다시 $\mathbf w$가 바뀜.
- **Q-learning + linear = ✗:** off-policy + bootstrap + FA가 모두 모임.

**Deadly triad** (Sutton & Barto 용어, 강의록 용어는 아님): **FA + bootstrapping + off-policy**. 셋 중 둘까지는 괜찮고 셋이 모이면 위험.

> **[헷갈림] off-policy에서 왜 발산하나? 사람 운전 데이터로 자율주행 정책을 만드는 경우로 설명하면?**
> - μ = 사람(고속 급차선변경을 거의 안 함), π = 현재 $\hat q$에 greedy, FA = "고속" 같은 feature 공유.
> 1. 초기 $\mathbf w$가 우연히 $\hat q(s',\text{급변경})$을 조금 높게 예측.
> 2. 데이터 속 $(s,\text{직진})$ 업데이트 시 target $R + \gamma\max_{a'}\hat q(s',a')$의 max가 부풀려진 급변경을 고름.
> 3. 사람이 급변경을 안 하니 $(s',\text{급변경})$을 실제 보상(사고)으로 교정하는 샘플이 **없음**. 남의 target으로만 쓰이고 자신은 업데이트 안 됨.
> 4. $(s,\text{직진})$ 값을 올리려 "고속" 가중치를 올리면, 그 feature를 공유하는 $(s',\text{급변경})$도 같이 올라감.
> 5. 더 커진 값이 다시 target → 무한히 커짐 = 발산.
>
> 비교: **Table**이면 $(s',\text{급변경})$ 칸은 틀린 채 멈춰 있을 뿐 커지지 않음. **On-policy**면 직접 급변경을 해 보고 사고로 교정됨. **MC**면 target이 $\hat q$를 참조하지 않아 고리가 없음.
> → 세 조건 모두 필요: 공유 파라미터가 오차를 옮기고, bootstrap이 그 오차를 다시 target으로 쓰고, off-policy라 교정 데이터가 없다.

> **[내 해석] "학습 중에는 문제를 파악 못 하고, 학습 끝나고 돌려 봤을 때 터지는 것?"** → 핵심은 맞다(직접 해 보고 교정받을 기회가 없음). 다만 두 경우로 나뉜다.
> - **완전 발산:** Q값/loss가 폭주하니 학습 중에 보인다. 다만 왜, 어떤 행동 때문인지는 알기 어렵다.
> - **과대평가만:** loss는 데이터에 있는 행동에 대해서만 계산되어 낮고 멀쩡해 보인다. 오차는 데이터에 없는 행동에 숨어 있고, argmax가 하필 그걸 골라 **배포 후 터진다.** 더 위험한 쪽.
> - 대응: 직접 해 보게 하기(online, DQN처럼 버퍼를 계속 새로 채움) 또는 데이터 밖으로 못 나가게 제한(offline RL).

### 1.8 Batch Methods: Experience Replay와 DQN

Incremental은 경험을 한 번 쓰고 버려서 sample efficient하지 않다. Batch는 "모은 경험 전체에 가장 잘 맞는 가치 함수"를 찾는다.

$$LS(\mathbf w) = \sum_{t=1}^T(v_t^\pi - \hat v(s_t,\mathbf w))^2 = \mathbb E_{\mathcal D}\left[(v^\pi - \hat v(s,\mathbf w))^2\right]$$

$\mathbb E_\pi$(정책의 진짜 분포, 알 수 없음) → $\mathbb E_{\mathcal D}$(모아 둔 데이터셋 평균).

**SGD with experience replay:** $\mathcal D$에서 무작위로 $\langle s, v^\pi\rangle$를 뽑아 SGD, 반복 → least squares 해로 수렴.

> **[헷갈림] E가 expectation(평균)인가? 써 놓은 걸 보면 그냥 mini-batch SGD 같은데?**
> $\mathbb E$ = expectation. 아래첨자가 "무엇에 대해 평균 내나". $\mathbb E_{\mathcal D}$는 그냥 데이터셋 평균.
> **[내 해석] "replay는 mini-batch SGD"** → 정확하다. 새로운 건 기법이 아니라 "RL 데이터를 이렇게 다뤄도 되고, 다뤄야 안정적"이라는 발상. 차이 하나: replay memory는 계속 새 경험이 들어오고 오래된 게 빠지는 **움직이는 데이터셋**.

**DQN**
1. ε-greedy로 $a_t$ 선택
2. $(s_t,a_t,r_{t+1},s_{t+1})$을 replay memory $\mathcal D$에 저장
3. $\mathcal D$에서 랜덤 mini-batch $(s,a,r,s')$
4. **고정된 예전 파라미터 $\mathbf w^-$**로 Q-learning target 계산
5. MSE 최소화

$$\mathcal L_i(\mathbf w_i) = \mathbb E_{s,a,r,s'\sim\mathcal D_i}\left[\left(r + \gamma\max_{a'}Q(s',a';\mathbf w_i^-) - Q(s,a;\mathbf w_i)\right)^2\right]$$

- $\mathbf w^-$: 얼려 둔 target network. 수천 스텝마다 $\mathbf w^- \leftarrow \mathbf w$.
- $i$: 반복 번호, $\mathcal D_i$: 그 시점의 replay memory.

| 문제 | 장치 | 효과 |
|---|---|---|
| 연속 샘플이 상관됨 (non-iid) | Experience replay | 섞어서 뽑아 상관을 깸 |
| 정답이 $\mathbf w$와 함께 움직임 | Fixed Q-target $\mathbf w^-$ | target을 잠시 고정 → 그 구간은 진짜 지도학습 회귀 |

> **[헷갈림] target network가 없을 땐 업데이트마다 target도 바뀌었나?** → 그렇다. 일반 Q-learning은 target과 예측이 같은 $\mathbf w$를 쓴다. semi-gradient라 target 쪽으로 미분은 안 하지만, target **값**은 매 스텝 새 $\mathbf w$로 다시 계산된다.
>
> | | target 계산 | 예측 |
> |---|---|---|
> | 일반 Q-learning | $\mathbf w$ (매 스텝 바뀜) | $\mathbf w$ |
> | DQN | $\mathbf w^-$ (수천 스텝 고정) | $\mathbf w$ |
>
> 발산 고리("$\mathbf w$ 고침 → target 즉시 커짐 → 또 고침")를 끊거나 늦춘다.

**Lecture 5 연결 (replay buffer):** replay 데이터는 **과거 여러 정책**이 만든 것 → **반드시 off-policy**. 그래서 Sarsa가 아니라 Q-learning.
- Sarsa target의 $A'$는 "현재 정책이 $S'$에서 고른 행동"이어야 하는데 버퍼의 $A'$는 과거 정책의 것.
- Q-learning target은 $A'$가 필요 없음. $(s,a,r,s')$만 있으면 됨.
- 운전 예시와의 차이: DQN 버퍼는 에이전트가 계속 직접 행동하며 새로 채운다 → 부풀려진 행동도 결국 시도되어 교정됨. 그래도 이론적 보장은 없고 경험적 안정화다.

**Atari:** 입력 최근 4프레임(한 장으론 속도/방향을 모름), 출력 18개 행동의 Q값(action out), 보상 = 점수 변화, 모든 게임에 같은 구조·하이퍼파라미터.

| 게임 | 둘 다 없음 | Fixed-Q만 | Replay만 | 둘 다 |
|---|---|---|---|---|
| Breakout | 3 | 10 | 241 | 317 |
| Enduro | 29 | 142 | 831 | 1006 |
| River Raid | 1453 | 2868 | 4103 | 7447 |
| Seaquest | 276 | 1003 | 823 | 2894 |
| Space Invaders | 302 | 373 | 826 | 1089 |

replay 효과가 대체로 더 크고, 둘 다 쓰면 최고. 둘 다 없으면 거의 학습 안 됨 = 수렴표의 ✗가 실제로 나타난 것.

> **[헷갈림] "아유 어려워"** → DQN은 세 줄로 충분:
> 1. DQN = Q-learning + 신경망. 원래 불안정한 조합.
> 2. 불안정한 이유: (a) 연속 데이터가 너무 비슷, (b) 정답이 학습할 때마다 움직임.
> 3. (a) → experience replay, (b) → target network.
> + 창고의 데이터는 옛 정책의 것 → off-policy → Q-learning.

### 1.9 Linear Least Squares (LSTD, LSPI)

선형이면 $LS(\mathbf w)$가 그릇 모양이라 **미분 = 0을 바로 푼다** (정규방정식).

$$\sum_t \mathbf x(s_t)(v_t^\pi - \mathbf x(s_t)^\top\mathbf w) = 0 \;\Rightarrow\; \mathbf w = \Big(\sum_t \mathbf x(s_t)\mathbf x(s_t)^\top\Big)^{-1}\sum_t \mathbf x(s_t)v_t^\pi$$

$O(N^3)$, incremental 갱신은 $O(N^2)$ ($N$ = feature 수).

- LSMC: $v_t^\pi \approx G_t$
- LSTD: $v_t^\pi \approx R_{t+1} + \gamma\hat v(S_{t+1},\mathbf w)$ → $\mathbf w = \big(\sum_t \mathbf x(S_t)(\mathbf x(S_t) - \gamma\mathbf x(S_{t+1}))^\top\big)^{-1}\sum_t \mathbf x(S_t)R_{t+1}$ ($\gamma\mathbf x(S_{t+1})$이 TD target에서 온 것만 보이면 됨)
- LSTD(λ): $G_t^\lambda$

**장점:** LSTD는 off-policy linear에서도 ✓ (조금씩 움직이다 발산하는 과정 자체가 없음).
**LSPI:** policy iteration 구조. 모은 경험 전체로 LSTDQ 평가 → greedy 개선 → 반복. 같은 데이터를 재사용하므로 off-policy. Linear (✓).
**한계:** 선형에서만 가능. feature가 많으면 역행렬이 무거움.

> **[내 해석] "선형으로 푸는 경우가 자주 있나? LSTD, LSPI는 거의 안 쓰일 것 같다"** → 대체로 맞다. 딥RL 실무에서 그대로 쓰는 경우는 드물다(feature 설계가 어렵고 신경망+SGD가 주류).
> 그래도 선형이 쓰이는 곳: 저차원 제어/고전 벤치마크(tile coding + linear Sarsa), 신경망의 마지막 층을 선형으로 보는 관점, RL 이론(수렴 분석은 대부분 선형).
> 가져갈 건 식이 아니라 개념: table ⊂ 선형, 선형 = 보장 있음, 비선형으로 가면 보장이 사라지고 replay/target network 같은 경험적 장치가 메운다.

---

## 2. 비교 정리

### 2.1 일반 딥러닝(지도학습) vs RL 가치 함수 근사

| | 지도학습 | RL VFA |
|---|---|---|
| 정답 | 데이터셋에 주어짐 | 없음. return/TD target으로 추정 |
| 정답의 성질 | 고정 | TD target은 $\mathbf w$에 따라 움직임 |
| 데이터 분포 | 고정 | 정책이 바뀌면 바뀜 (non-stationary) |
| 샘플 관계 | iid | 연속 상태끼리 상관 (non-iid) |
| 데이터 수집 | 미리 모아 둠 | 에이전트가 직접 행동 (exploration) |
| 수렴 | 대체로 잘 됨 | TD + 비선형 + off-policy면 발산 가능 |
| 대응 장치 | | replay(상관), target network(움직이는 정답), 수렴표(위험 조합) |

> 지도학습 = 고정된 데이터, 고정된 정답. RL = 데이터도 정답도 내 학습 결과에 따라 움직인다.
> Lecture 5의 "일반 ML엔 왜 on/off-policy가 없나"의 답: 데이터를 내 정책이 만들기 때문.

### 2.2 MC vs TD (FA 위에서)

| | MC | TD |
|---|---|---|
| target | $G_t$ | $R + \gamma\hat v(S',\mathbf w)$ |
| bias | 없음 | 있음 |
| target이 $\mathbf w$에 의존? | 아니오 → 진짜 지도학습 | 예 → 움직이는 과녁, semi-gradient |
| 수렴 | 거의 항상 ✓ | 비선형/off-policy에서 ✗ |

### 2.3 Incremental vs Batch

| | Incremental | Batch (replay) | Batch (least squares) |
|---|---|---|---|
| 데이터 사용 | 한 번 쓰고 버림 | 저장해서 반복 사용 | 저장해서 한 번에 풂 |
| 방식 | 매 스텝 SGD | 랜덤 mini-batch SGD | 정규방정식 |
| 근사 함수 | 아무거나 | 아무거나 (DQN) | 선형만 |
| on/off | 둘 다 가능 | 사실상 off-policy | off-policy |

### 2.4 Table vs Linear vs Non-linear

| | Table | Linear | Non-linear (신경망) |
|---|---|---|---|
| feature | one-hot | 사람이 설계 | 스스로 학습 |
| 일반화 | 없음 | 있음 | 강함 |
| 간섭 | 없음 | 있음 | 있음 |
| 목표 함수 | | 그릇 모양 (global) | local optimum 존재 |
| 보장 | 가장 강함 | 중간 | 가장 약함 |

---

## 3. 이해를 도운 비유와 직관

| 비유 / 직관 | 무엇을 이해하게 했나 | 주의점 |
|---|---|---|
| **학생별 성적표 vs 예측 공식** | table vs FA, 일반화 | 공식은 모두를 정확히 맞출 수 없음 |
| **틀린 만큼 × 책임 있는 만큼** | $(\text{target}-\hat v)\nabla\hat v$의 두 항 | 선형이면 "책임" = feature 값 |
| **A, B, C 숫자 예시** | one-hot = table, 일반화와 간섭 | |
| **서로 답을 베끼는 학생들** | bootstrap + FA + off-policy 발산 | 일부만 채점(off-policy)하면 오답이 퍼짐 |
| **사람 운전 데이터 + 급차선변경** | off-policy 발산의 구체적 고리 | offline RL이 따로 연구되는 이유 |
| **문제집 섞어 풀기 / 채점표 일주일 고정** | experience replay / target network | |
| **과녁 고정하고 영점 잡기** | target network | |
| **replay = mini-batch SGD** (내 해석) | 기법은 같고 발상이 새로움 | 데이터셋이 계속 바뀜 |

---

## 4. 전체 흐름 (복습 순서)

```
[Lecture 3~5] 전부 table (유한 s, a)
        │  상태가 너무 많거나 연속 → 저장 불가, 일반화 없음
        ▼
함수로 근사: v̂(s,w), q̂(s,a,w)  (w는 상태들이 공유)
        │  어떻게 배우나?
        ▼
SGD: Δw = α(target − v̂)∇v̂   ← 딥러닝 MSE 회귀와 동일 (chain rule)
        │  가장 단순한 경우
        ▼
선형 FA: ∇v̂ = x(S) → "오차 × feature"
        │  one-hot feature면 = table  (table ⊂ 선형)
        ▼
Prediction: target 자리에 MC(G_t) / TD(R+γv̂) / TD(λ)
        │  TD는 target이 w에 의존 → semi-gradient
        ▼
Control: v̂ → q̂, ε-greedy (GPI). Sarsa(on) / Q-learning(off)
        │
        ▼
수렴표: ✗는 전부 TD. FA + bootstrap + off-policy = 위험
        │  Q-learning + 신경망은 이론상 ✗✗
        ▼
DQN: experience replay(상관 깨기) + target network w⁻(정답 고정)
        │  replay = 옛 정책 데이터 → off-policy → Q-learning
        ▼
선형이면 least squares로 한 번에 (LSTD, LSPI) → off-policy에서도 수렴
```

**다시 볼 때 추천 순서**
1. 0장 표와 2.1(딥러닝 비교)로 위치 잡기
2. 1.3의 딥러닝 대응표로 update 식이 "그냥 회귀"임을 확인
3. 1.4의 A, B, C 예시로 일반화/간섭 감 잡기
4. 1.5의 target 표 (MC vs TD)
5. 1.7 수렴표 + 운전 예시
6. 1.8 DQN 세 줄 요약 → 상세
7. 1.9는 개념만

---

## 5. 강의 후 추가 질문으로 정리된 것 (DQN target과 다음 강의 연결)

**(1) VFA와 policy gradient는 같은 계층의 방법론인가?**
> **[교정]** 한 칸 어긋나 있다. 같은 계층은 **Value-based vs Policy-based**다.
>
> | | 학습하는 것 | 정책은? | 강의 |
> |---|---|---|---|
> | Value-based | 가치 $\hat q(s,a,\mathbf w)$ | 암묵적 ($\hat q$에 greedy/ε-greedy) | Lecture 5, 6 |
> | Policy-based | 정책 $\pi_\theta(a\mid s)$ | 직접 파라미터화 | Lecture 7 |
> | Actor-Critic | 둘 다 | 정책(actor)을 가치(critic)의 도움으로 | Lecture 7 후반 |
>
> VFA는 다른 축(**표 vs 함수**)의 개념으로, "함수로 근사한다"는 **표현 도구**다. policy gradient도 정책을 함수로 근사하고($\theta$ = Lecture 6의 $\mathbf w$ 역할), actor-critic의 critic은 바로 Lecture 6의 VFA다.

**(2) state는 연속이어도 되고, action은 연속이면 어렵다?**
> **[내 해석]** 맞다. Lecture 6 강의록에 연속 행동 얘기가 직접 나오진 않는다. value-based 전반의 한계이고 Lecture 7의 동기로 나온다.
> - **State = 함수의 입력:** 어떤 실수 벡터든 넣으면 값이 나온다 → FA로 해결.
> - **Action = 고르는 대상:** $\arg\max_a\hat q(s,a)$로 모든 행동 중 최대를 찾아야 한다 → 연속이면 매 스텝 최적화 문제.
>
> | | 유한 | 연속 |
> |---|---|---|
> | State | Lecture 3~5 (table) | Lecture 6 (FA) |
> | Action | Lecture 5, 6 (argmax 가능) | 어려움 → Lecture 7 (정책을 직접 학습해 argmax 회피) |

**(3) 연속 행동의 argmax 문제는 배포 때만의 문제 아닌가? 학습 때는 Q의 max 값을 쓰면 되니까.**
> **[교정]** 학습 때도 문제다. **max 값을 구하는 것과 argmax를 구하는 것은 같은 탐색**이다(최대값만 꺼내는 지름길은 없음). 학습 중 필요한 곳:
> 1. Target 계산 $r + \gamma\max_{a'}Q(s',a';\mathbf w^-)$: mini-batch 샘플마다.
> 2. 학습 중 ε-greedy 행동 선택의 greedy 부분.
> 배포 때는 2번만 필요하니 오히려 학습 때 부담이 더 크다. Sarsa는 1번을 피하지만 2번은 여전히 필요.

**(4) 데이터 $(s,a,r,s',a')$의 $a'$를 그냥 Q에 넣으면 되지 않나?**
> 그러면 **Sarsa**가 된다. target의 "다음 행동 자리"만 다르다.
> $$\text{Sarsa: } r + \gamma Q(s', \underbrace{a'}_{\text{기록된 행동}}) \qquad \text{Q-learning: } r + \gamma\max_{a'}Q(s',a')$$
> - 기록된 $a'$ → 그 행동을 고른 정책의 가치를 배움.
> - max → 지금 기준 최선 행동, 결국 $q_*$를 배움.
> - replay 버퍼의 $a'$는 **과거 정책들**이 고른 것 → 넣으면 "과거 여러 정책이 섞인 것의 가치"를 배움. 그래서 DQN 버퍼엔 $a'$를 저장하지 않고 $(s,a,r,s')$만 저장한다.
> - 딜레마: 기록된 $a'$(쉬움, on-policy, replay 불가) vs max(replay 가능, 연속 행동이면 계산 어려움). 이후 연구(예: DDPG)는 max를 대신 계산해 주는 정책 네트워크를 따로 학습한다 → Lecture 7 actor-critic과 연결.

**(5) 그럼 $\max_{a'}Q(s',a';\mathbf w^-)$는 어디서 계산되나?**
> **학습 스텝마다 target network에 $s'$를 넣어 그 자리에서 새로 계산**한다. 데이터에서 꺼내는 게 아니다.
> 1. 버퍼에서 $(s,a,r,s')$ 샘플
> 2. $s'$를 target network($\mathbf w^-$)에 입력
> 3. **모든 행동의 Q값을 한 번에 출력** (Atari 18개)
> 4. 그중 최대 → $\max_{a'}Q(s',a';\mathbf w^-)$
> 5. target $= r + \gamma\times$(4번), 예측 $Q(s,a;\mathbf w)$와 차이로 $\mathbf w$ 업데이트
>
> ```python
> q_next = target_net(s_next)          # [18] s'의 모든 행동 Q값
> target = r + gamma * q_next.max()
> ```
> - 1.2의 **action out** 구조가 필요한 이유: forward 한 번으로 모든 행동 Q값 → max 즉시.
> - "s'에서 무엇이 최선인가"를 매번 현재 네트워크가 판단 → 데이터가 옛 정책 것이어도 "지금 기준 최선"으로 배울 수 있음 = off-policy의 핵심.
> - 연속 행동이면 출력 칸을 무한히 만들 수 없음 → max 불가.

**(6) Sarsa와 Q-learning 차이를 내 말로 + freeze되는 건 target인가?**
> **[내 해석]** "Sarsa는 target의 다음 행동까지 데이터 안에 이미 기록된 것을 쓰고, Q-learning은 다음 행동을 지금 관심 정책(현재 Q의 greedy)으로 직접 골라서 가져온다" → 맞다.
>
> **[교정]** freeze되는 건 target **숫자**가 아니라 target을 **계산하는 네트워크의 파라미터 $\mathbf w^-$**다.
> ```python
> q_next = target_net(s_next)          # target_net(w⁻): frozen
> target = r + gamma * q_next.max()
> pred   = q_net(s)[a]                 # q_net(w): 매 스텝 학습
> loss   = (target - pred) ** 2
> ```
> target은 매 스텝 새로 계산되지만, 같은 $\mathbf w^-$로 계산하니 같은 $s'$엔 늘 같은 값 → "정답 고정" 효과. 수천 스텝마다 $\mathbf w^- \leftarrow \mathbf w$.
>
> **두 축은 별개다:**
>
> | 질문 | 선택지 | 누가 정함 |
> |---|---|---|
> | $s'$에서 **어떤 행동**의 Q를 쓰나? | 기록된 $a'$ vs $\max$ | Sarsa vs Q-learning (Lecture 5) |
> | 그 Q를 **어떤 파라미터**로 계산하나? | 현재 $\mathbf w$ vs 얼린 $\mathbf w^-$ | 일반 Q-learning vs DQN (Lecture 6) |
>
> DQN = (max) + (얼린 $\mathbf w^-$) → $r + \gamma\max_{a'}Q(s',a';\mathbf w^-)$.

---

## 최종 Remind (1~2분)

- **Lecture 6 = Lecture 4, 5의 알고리즘에서 "표"를 "함수"로 바꾼 것.** 뼈대는 그대로.
- **왜:** 상태가 너무 많거나 연속 → 표 저장 불가, 안 가 본 상태는 모름. → $\hat v(s,\mathbf w)$, $\mathbf w$는 상태들이 공유 → **일반화**(이자 간섭).
- **업데이트:** $\Delta\mathbf w = \alpha(\text{target} - \hat v)\nabla_{\mathbf w}\hat v$. 딥러닝의 MSE 회귀에서 $y$ 자리에 target을 넣은 것. chain rule로 "오차 × 출력의 gradient".
- **선형:** $\hat v = \mathbf x(S)^\top\mathbf w$, 업데이트 = α × 오차 × feature. **one-hot feature = table.** 목표가 그릇 모양이라 보장이 좋음.
- **target:** MC는 $G_t$(지도학습, 안전), TD는 $R + \gamma\hat v(S',\mathbf w)$(움직이는 정답, semi-gradient = target은 미분 안 함).
- **Control:** $\hat q$ + ε-greedy. Sarsa(on) / Q-learning(off) 차이는 Lecture 5 그대로. target policy는 "현재 추정치에 greedy", ground truth($q_*$)가 아님.
- **수렴표:** ✗는 전부 TD. **FA + bootstrap + off-policy**가 모이면 linear에서도 발산. Q-learning은 linear에서 ✗. 이유: 데이터에 없는 행동의 부풀려진 값이 교정 없이 남의 target이 되고, 공유 파라미터로 스스로를 키움. 과대평가만 된 경우는 loss가 멀쩡해 보이다가 배포 후 터짐.
- **DQN:** Q-learning + 신경망. **replay**(= mini-batch SGD, 상관 깨기) + **target network $\mathbf w^-$**(정답을 수천 스텝 고정). replay 데이터는 옛 정책 것 → off-policy → Sarsa 불가, Q-learning 사용. Atari에서 둘 다 써야 최고.
- **Least squares:** 선형이면 정규방정식으로 한 번에(LSTD), off-policy에서도 수렴, control은 LSPI. 실무엔 드물지만 "선형 = 보장"의 기준점.
- **DQN target 해부:** 버퍼엔 $(s,a,r,s')$만. $s'$를 target network에 넣어 모든 행동 Q값을 받고 max. "어떤 행동?"(기록된 $a'$ = Sarsa / max = Q-learning)과 "어떤 파라미터?"(현재 $\mathbf w$ / 얼린 $\mathbf w^-$ = DQN)는 별개의 축. freeze되는 건 target 숫자가 아니라 계산기 $\mathbf w^-$.
- **다음 강의로:** 같은 계층은 Value-based vs Policy-based(VFA는 둘 다 쓰는 도구). state 연속은 FA로 해결, action 연속은 max/argmax(학습 target과 행동 선택 모두)가 막힘 → Lecture 7 policy gradient.
- **지도학습과의 차이 한 줄:** 지도학습은 고정된 데이터·정답, RL은 데이터도 정답도 내 학습에 따라 움직인다.
