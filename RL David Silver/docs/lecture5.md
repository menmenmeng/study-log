# Lecture 5 복습 노트: Model-Free Control

> David Silver RL 강의 Lecture 5 기준. 용어와 순서는 강의록을 따른다.
> 이 문서는 "무엇을 배웠나"와 함께 "어디서 헷갈렸고, 어떻게 이해하니 풀렸나"를 남기기 위한 것이다.
> 표시 규칙: **[헷갈림]** = 실제로 질문했거나 막혔던 지점, **[교정]** = 처음 이해에서 고친 부분, **[비유]** = 이해에 도움 된 직관.

---

## 0. 한눈에 보는 위치

|  | 모델(P, R)을 안다 | 모델을 모른다 |
|---|---|---|
| **Prediction** (주어진 π 평가) | Lecture 3 (DP) | Lecture 4 (MC, TD) |
| **Control** (최적 π 찾기) | Lecture 3 (DP) | **Lecture 5** |

Lecture 5의 뼈대는 **Lecture 3의 GPI(평가 + 개선) 구조에 Lecture 4의 MC/TD 추정을 끼워 넣은 것**이다.
그래서 처음 보면 "3, 4의 연장이고 새 개념이 별로 없다"고 느껴진다. 실제로 그렇다. 다만 model-free로 넘어오면서 **새로 생긴 문제 세 가지**가 있고, Lecture 5는 그 세 가지를 푸는 과정이다.

1. **V 대신 Q:** 모델이 없으면 V로는 행동을 고를 수 없다.
2. **Exploration:** 정책이 곧 데이터 수집기라서 greedy만 하면 탐험이 멈춘다. (DP에는 없던 문제)
3. **On/off-policy:** 행동하는 정책과 배우는 정책을 분리할 수 있고, 분리하면 보정이 필요하거나(importance sampling) 특별한 구조가 필요하다(Q-learning).

---

## 1. 흐름 따라가기

### 1.1 왜 model-free control이 필요한가

- MDP를 모르지만 경험은 샘플링할 수 있을 때 (로봇, 실제 환경)
- MDP를 알긴 하지만 너무 커서 샘플링 말고는 쓸 수 없을 때 (바둑: 상태 약 10^170개, 모든 s'에 대해 ∑를 돌릴 수 없음)

> **[헷갈림] 바둑은 상대의 마음에 따라 다음 상태가 달라지는데 P를 안다고 할 수 있나?**
> 맞는 지적이다. 상대가 모르는 사람이면 내 입장에서 P는 모른다.
> Silver가 "안다"고 한 의미는 (1) **게임 규칙**(돌을 두면 판이 어떻게 바뀌는지)은 완벽히 알고, (2) 상대를 self-play나 정해진 정책으로 두면 시뮬레이션이 가능하다는 것이다. 그래도 너무 커서 샘플링으로만 쓸 수 있다.
> 상대를 환경으로 볼지 별도 모델로 볼지는 Lecture 10(Games)에서 다룬다.

### 1.2 On-policy와 Off-policy (첫 정의)

- **On-policy** ("learn on the job"): π를 따라 행동한 경험으로 **바로 그 π**를 배운다.
- **Off-policy** ("look over someone's shoulder"): 다른 정책 μ가 만든 경험으로 π를 배운다.

용어:
- **behaviour policy μ**: 실제로 행동해서 데이터를 만드는 정책
- **target policy π**: 가치를 알고 싶은 / 개선하고 싶은 정책

μ라는 새 기호는 이 둘을 구분하려고 등장한다.

> **[헷갈림] 일반 ML에는 이런 구분이 없는데 왜 필요한가?**
> 일반 지도학습은 **데이터가 고정되어 주어진다.** 모델이 무엇을 예측하든 데이터는 안 바뀐다.
> RL에서는 **정책이 데이터를 만든다.** 어떤 행동을 하느냐에 따라 어떤 상태를 보게 될지가 달라진다.
> 그래서 "이 데이터를 누가 만들었나(μ)"와 "무엇을 배우려 하나(π)"를 따로 적어야 한다.
> ML 언어로는, μ ≠ π이면 학습 데이터 분포와 목표 분포가 다른 **distribution shift** 상황이다.

이 시점에는 정의만 알고 감이 잘 안 온다. 진짜 이해는 **1.12 Q-learning과 2.2 비교**에서 생긴다.

### 1.3 출발점: GPI 복습

Lecture 3의 policy iteration:
1. **Policy evaluation**: v_π 추정
2. **Policy improvement**: v_π에 대해 greedy하게 π' 생성

이걸 반복하면 π*로 간다(GPI). 자연스러운 아이디어는 "evaluation을 MC로 바꾸면 되지 않나?"인데, 그러면 **문제가 두 개** 생긴다.

> **[확인됨] Lecture 3의 policy improvement는 "v_π 계산 → q_π 계산 → q가 가장 큰 행동을 하도록 π 업데이트"인가?** 그렇다.
>
> $$q_\pi(s,a) = \mathcal{R}_s^a + \gamma \sum_{s'} \mathcal{P}_{ss'}^a\, v_\pi(s')$$
> $$\pi'(s) = \arg\max_a q_\pi(s,a)$$
>
> 보충: Lecture 3에서는 보통 q를 표로 따로 저장하지 않고, 개선할 때마다 첫 줄을 즉석에서 계산한다.

### 1.4 문제 1: V로는 모델 없이 greedy improvement를 할 수 없다

V에 대해 greedy하게 행동을 고르는 식:

$$\pi'(s) = \arg\max_a \Big[\mathcal{R}_s^a + \gamma \sum_{s'} \mathcal{P}_{ss'}^a V(s')\Big]$$

(강의록 슬라이드에는 γ가 빠져 있는데, 원래는 있어야 맞다.)

괄호 안에 **R과 P가 들어 있다.** V는 상태의 가치만 알려주고, "행동 a를 하면 어디로 가는지"는 모델이 알려준다. model-free에서는 P, R을 모르므로 이 식을 쓸 수 없다.

해결: **Q를 직접 추정한다.**

$$\pi'(s) = \arg\max_a Q(s,a)$$

Q의 정의를 펼치면 위 괄호 안과 같다. 즉 **Q는 one-step lookahead를 값 안에 이미 품고 있다.** 그래서 Q가 있으면 argmax만 하면 되고 모델이 필요 없다.

- 대가: 저장할 값이 |S|개에서 |S|×|A|개로 늘어난다.
- Q는 경험 샘플 (s, a, r, s')로 직접 추정된다. 실제로 일어난 r과 s'가 P와 R의 역할을 대신한다.

> **[내 정리, 확인됨]** "Lecture 3에서는 V를 계산해서 그걸로 Q를 만들고 π를 계산했다. 여기서는 P, R을 모르니 V를 계산해 놔도 Q를 다시 만들 수 없다. 그래서 처음부터 V가 아니라 Q를 추정한다." → 정확함.

### 1.5 V와 Q는 어떤 관계인가 (MC로 Q 추정하기)

GPI with action-value function:
- **Policy evaluation:** Monte-Carlo로 Q ≈ q_π
- **Policy improvement:** Q에 대해 greedy (→ 곧 ε-greedy로 바뀜)

MC 업데이트는 인덱스만 바뀐다.

Lecture 4 (상태 s를 방문할 때마다):
$$N(s) \leftarrow N(s) + 1, \qquad V(s) \leftarrow V(s) + \frac{1}{N(s)}\big(G_t - V(s)\big)$$

Lecture 5 (상태-행동 쌍 (s,a)를 방문할 때마다):
$$N(s,a) \leftarrow N(s,a) + 1, \qquad Q(s,a) \leftarrow Q(s,a) + \frac{1}{N(s,a)}\big(G_t - Q(s,a)\big)$$

여기서 G_t는 "s에서 **행동 a를 실제로 한 뒤** 이후 π를 따랐을 때의 return"이다.

> **[헷갈림] 둘 다 G_t − (추정값)을 쓴다. V와 Q는 대치 관계인가, 계층 관계인가?**
> 둘 다 맞다. **둘 다 G_t의 평균이고, 동시에 계층관계가 있다.** 차이는 "어떤 조건으로 묶어서 평균을 내느냐"다.
>
> $$v_\pi(s) = \mathbb{E}_\pi[\,G_t \mid S_t = s\,], \qquad q_\pi(s,a) = \mathbb{E}_\pi[\,G_t \mid S_t = s,\ A_t = a\,]$$
>
> Q는 같은 G_t를 행동별로 **더 잘게** 나눈 평균이다. 잘게 나눈 평균을 다시 가중평균하면 큰 평균이 된다.
>
> $$v_\pi(s) = \sum_a \pi(a \mid s)\, q_\pi(s,a)$$
>
> - Q와 π가 있으면 V는 모델 없이 만들 수 있다.
> - V만 있으면 Q를 만들려면 모델이 필요하다.
>
> 이 **비대칭**이 곧 "model-free control은 Q로 해야 한다"의 이유다. V에는 행동별 정보가 평균으로 뭉개져 있다.
>
> **[비유]** V(s) = "3반 평균 점수", Q(s,a) = "3반에서 공부법 a를 쓴 학생들의 평균 점수". 같은 학생 점수(G_t)를 공부법별로 칸을 나눠 평균낸 것이고, 공부법별 평균을 학생 비율 π(a|s)로 가중평균하면 반 평균이 된다.

> **[헷갈림] 행동이 연속이면?**
> 지금은 고민하지 않아도 된다. Lecture 5는 **tabular**(상태·행동이 유한해서 표로 저장) 가정이다.
> 연속 행동이면 (1) 표로 저장 불가, (2) argmax 자체가 매 스텝 풀어야 하는 최적화 문제가 된다.
> → Lecture 6(function approximation), Lecture 7(policy gradient: Q를 거치지 않고 π를 직접 학습)에서 다룬다.

### 1.6 문제 2: greedy만 하면 탐험이 멈춘다

강의록의 **문 두 개 예시**:

| 시도 | 행동 | 보상 | 추정값 |
|---|---|---|---|
| 1 | 왼쪽 | 0 | V(left) = 0 |
| 2 | 오른쪽 | +1 | V(right) = +1 |
| 3 | 오른쪽 | +3 | V(right) = +2 |
| 4 | 오른쪽 | +2 | V(right) = +2 |

greedy는 계속 오른쪽만 연다. 왼쪽은 딱 한 번 해봤을 뿐인데, 그 한 번이 운 나빴다면 영원히 모른다. ("Are you sure you've chosen the best door?")
(상태가 하나뿐이라 V로 썼지만 의미는 Q(s, left)다.)

> **[헷갈림 → 확인됨] 여기서 greedy는 policy improvement의 greedy인가?** 그렇다.
> improvement에서 π'(s) = argmax_a Q(s,a)로 **결정적 정책**을 만들면 안 된다는 말이다.
>
> 왜 Lecture 3에서는 괜찮았고 여기서는 문제인가:
> - Lecture 3: 평가를 **모델로** 했으니, 정책이 뭐든 모든 행동의 값이 계산됐다 (full-width backup).
> - Lecture 5 (on-policy MC): **개선한 그 정책으로 다음 데이터를 모은다.** 그래서
>   greedy 정책 → 다른 (s,a)는 방문 안 함 → 그 Q는 업데이트 안 됨 → 틀린 Q로 다음 개선.
>
> **[핵심 문장] 정책이 곧 데이터 수집기다.** 이게 DP와 model-free control의 가장 큰 차이다.

### 1.7 ε-greedy exploration

행동이 m개일 때: 확률 1−ε로 greedy, 확률 ε로 m개 중 균등 무작위.

$$\pi(a \mid s) = \begin{cases} \dfrac{\varepsilon}{m} + 1 - \varepsilon & \text{if } a = \arg\max_{a'} Q(s,a') \\[2mm] \dfrac{\varepsilon}{m} & \text{otherwise} \end{cases}$$

**왜 greedy 행동만 ε/m + 1 − ε인가:** 무작위 경로(확률 ε)에서도 greedy 행동이 1/m 확률로 뽑힌다. 그래서 greedy 행동은 두 경로의 확률을 모두 받는다.

예: m = 4, ε = 0.1 → greedy 0.925, 나머지 각 0.025 (합 1).
모든 행동이 최소 ε/m > 0 확률을 가지므로 문 예시처럼 "영원히 안 해보는" 일이 사라진다.

#### ε-greedy policy improvement 정리

> 임의의 ε-greedy 정책 π에 대해, q_π에 대한 ε-greedy 정책 π'는 개선이다: v_π'(s) ≥ v_π(s).

ε-greedy는 일부러 엉뚱한 행동을 하니 개선이 보장되는지 따로 증명해야 한다.

$$\begin{aligned}
q_\pi(s, \pi'(s)) &= \sum_a \pi'(a \mid s)\, q_\pi(s,a) \\
&= \frac{\varepsilon}{m} \sum_a q_\pi(s,a) + (1-\varepsilon) \max_a q_\pi(s,a) \\
&\ge \frac{\varepsilon}{m} \sum_a q_\pi(s,a) + (1-\varepsilon) \sum_a \frac{\pi(a \mid s) - \frac{\varepsilon}{m}}{1-\varepsilon}\, q_\pi(s,a) \\
&= \sum_a \pi(a \mid s)\, q_\pi(s,a) = v_\pi(s)
\end{aligned}$$

| 줄 | 의미 |
|---|---|
| 1 | π'가 확률적이라 q_π(s, π'(s))는 "π'가 고를 행동에 대한 q_π의 기댓값". 첫 행동만 π', 이후는 π. |
| 2 | ε-greedy 정의 대입. 모두 ε/m씩, greedy만 추가로 1−ε. |
| 3 | **핵심 트릭: max ≥ 어떤 가중평균.** 가중치 w_a = (π(a\|s) − ε/m)/(1−ε)가 확률분포여야 함. |
| 4 | 전개하면 ε/m 항이 상쇄되고 v_π(s)만 남음. |

가중치가 확률분포인 이유:
- **0 이상:** π도 ε-greedy라 모든 a에서 π(a|s) ≥ ε/m. ← "π도 ε-greedy" 가정이 쓰이는 곳
- **합이 1:** (1 − m·ε/m)/(1−ε) = 1

**왜 하필 그 가중치?** 4줄에서 v_π(s)가 나오도록 **거꾸로 맞춰 만든** 것. 마침 확률분포라서 "max ≥ 평균"을 쓸 수 있었다.
마지막으로 q_π(s, π'(s)) ≥ v_π(s)가 모든 s에서 성립하면 v_π' ≥ v_π (Lecture 3의 policy improvement theorem).

### 1.8 Monte-Carlo Control과 GLIE

**MC policy iteration:** 평가 = MC로 Q = q_π, 개선 = ε-greedy.
**MC control (실제 버전):** 평가를 수렴까지 하지 않고, **에피소드마다** Q ≈ q_π로 조금 업데이트하고 바로 개선.
(Lecture 3의 modified policy iteration / value iteration과 같은 아이디어: 평가가 대충이어도 개선을 자주 하면 GPI는 최적으로 간다.)

#### 왜 GLIE가 필요한가

on-policy ε-greedy는 **자기가 따르는 ε-greedy 정책의 가치**를 배운다. ε이 고정이면 "최선의 ε-greedy 정책"에서 멈추지 진짜 π*에 도달하지 않는다.

**GLIE (Greedy in the Limit with Infinite Exploration):**

1. 무한한 탐험: $\lim_{k \to \infty} N_k(s,a) = \infty$
2. 극한에서 greedy: $\lim_{k \to \infty} \pi_k(a \mid s) = \mathbf{1}\big(a = \arg\max_{a'} Q_k(s,a')\big)$

- k = 에피소드 번호, N_k(s,a) = k번째까지 (s,a) 방문 횟수
- 1번이 필요한 이유: Q가 G_t의 **평균**이라 대수의 법칙상 샘플이 무한히 쌓여야 참값에 수렴
- 𝟏(·) = indicator. 2번은 "결국 argmax 행동 확률 1, 나머지 0"
- 두 조건은 반대 방향(계속 탐험 vs 결국 멈춤)이고, **ε을 천천히 줄여서** 동시에 만족시킨다.

예: ε_k = 1/k
- ε_k → 0 이므로 조건 2 만족
- ∑ 1/k(조화급수)는 발산 → 모든 행동이 무한히 시도됨 → 조건 1 만족
- 1/k² 처럼 너무 빨리 줄이면 합이 유한해서 탐험이 사실상 멈출 수 있다

#### GLIE MC Control 알고리즘

1. k번째 에피소드를 π로 샘플: {S_1, A_1, R_2, …, S_T} ~ π
2. 에피소드의 각 (S_t, A_t)에 대해
   $$N(S_t,A_t) \leftarrow N(S_t,A_t)+1, \quad Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \frac{1}{N(S_t,A_t)}\big(G_t - Q(S_t,A_t)\big)$$
3. 개선: ε ← 1/k, π ← ε-greedy(Q)

> **Theorem.** GLIE MC control은 Q(s,a) → q*(s,a)로 수렴한다.

미묘한 점: π가 매 에피소드 바뀌므로 Q(s,a)에 쌓이는 G_t는 서로 다른 정책의 return이 섞인 것이다. 정책이 점점 덜 바뀌면서 극한에서 이 차이가 사라진다는 게 정리의 내용.

**Blackjack 예시:** Lecture 4에서는 고정 정책("20 이상이면 stick")의 v_π를 구했다. 여기서는 GLIE MC control로 **최적 정책 자체**를 경험만으로 찾는다.

### 1.9 On-policy TD Control: Sarsa

TD의 장점(분산 작음, 온라인, 끝나지 않는 에피소드에서도 학습)을 control에 쓰자: 평가 부분을 MC → TD로 바꾸고 **매 time-step** 업데이트.

$$Q(S,A) \leftarrow Q(S,A) + \alpha\Big(R + \gamma\, Q(S',A') - Q(S,A)\Big)$$

비교 (Lecture 4 TD(0)):
$$V(S) \leftarrow V(S) + \alpha\Big(R + \gamma\, V(S') - V(S)\Big)$$

- **이름:** 업데이트 한 번에 S, A, R, S', A'가 필요해서 Sarsa.
- **왜 V(S') 대신 Q(S',A')?** v_π(S') = ∑ π(a'|S') q_π(S',a')이고 A' ~ π이므로, Q(S',A')는 V(S')의 **샘플 하나짜리 추정**이다. (1.5의 계층관계가 여기서 쓰인다)
- **왜 on-policy?** A'를 고른 정책(ε-greedy)으로 **실제로 그 A'를 다음에 실행**한다. 그래서 배우는 건 "ε-greedy로 계속 행동하는 나"의 가치.

> **[교정] "Sarsa는 TD와 V/Q만 다를 뿐 사실상 동일하다"** → 맞다. Lecture 4 TD(0)를 Q로 옮긴 것이다.

#### Sarsa 알고리즘

```
Q(s,a) 임의 초기화, Q(terminal, ·) = 0
각 에피소드:
    S 초기화
    S에서 Q 기반 ε-greedy로 A 선택
    각 스텝:
        A 실행, R, S' 관측
        S'에서 Q 기반 ε-greedy로 A' 선택
        Q(S,A) ← Q(S,A) + α[R + γQ(S',A') − Q(S,A)]
        S ← S', A ← A'          # 뽑은 A'를 그대로 다음에 실행
    S가 terminal이면 종료
```

- **정책 개선 단계가 따로 없다.** 정책 = "현재 Q에 대한 ε-greedy"라서 Q가 바뀌면 정책도 자동으로 바뀐다. 매 스텝 평가와 개선이 동시에 (GPI의 가장 극단적 형태).
- Q(terminal, ·) = 0: 끝난 뒤 받을 보상이 없으니까 (Lecture 4의 V(terminal) = 0과 같은 이유).

#### 수렴 조건

> **Theorem.** (1) π_t가 GLIE, (2) step-size가 Robbins-Monro 조건을 만족하면 Q → q*.
> $$\sum_{t=1}^{\infty} \alpha_t = \infty, \qquad \sum_{t=1}^{\infty} \alpha_t^2 < \infty$$

- ∑α = ∞: 초기값이 아무리 틀려도 **충분히 멀리 이동**할 수 있어야 한다.
- ∑α² < ∞: step이 결국 충분히 작아져야 **노이즈가 상쇄되고 한 점에 멈춘다.**
- α_t = 1/t가 대표 예. MC의 1/N(s,a)가 바로 이 형태.

**Windy Gridworld:** 바람이 위로 미는 격자, 매 스텝 −1, ε = 0.1, α = 0.5. 처음엔 에피소드 하나에 수천 스텝 → 학습되면 빨리 끝난다.
TD의 장점이 보이는 예: 초반 정책은 목표에 오래 못 닿는다. **MC는 에피소드가 끝나야** 업데이트하니 그동안 못 배우지만, Sarsa는 매 스텝 −1을 받으며 **에피소드 도중에** 행동을 바꾼다.

### 1.10 n-step Sarsa와 Sarsa(λ)

Lecture 4의 n-step TD, TD(λ), eligibility trace를 Q로 옮긴 것. 새 아이디어는 거의 없다.

**n-step Q-return:**
$$q_t^{(n)} = R_{t+1} + \gamma R_{t+2} + \cdots + \gamma^{n-1} R_{t+n} + \gamma^n Q(S_{t+n}, A_{t+n})$$
$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\big(q_t^{(n)} - Q(S_t, A_t)\big)$$

- n = 1이면 Sarsa, n = ∞이면 MC. 기호가 G가 아니라 q인 건 "Q를 위한 target" 표시.

**Forward view Sarsa(λ):**
$$q_t^\lambda = (1-\lambda) \sum_{n=1}^{\infty} \lambda^{n-1}\, q_t^{(n)}$$

- λ^{n−1}: 먼 n일수록 가중치가 기하급수적으로 작아짐 (가까운 미래를 더 믿음)
- (1−λ): ∑λ^{n−1} = 1/(1−λ)이므로 가중치 합을 1로 만드는 정규화
- 에피소드가 끝난 뒤의 n들은 모두 MC return과 같은 값 → 남은 가중치가 MC return에 몰린다 (Lecture 4에서 이해한 내용 그대로)
- **이론용:** 미래를 봐야 계산되므로 에피소드가 끝나야 업데이트 가능

**Backward view Sarsa(λ) (구현용):**
$$E_0(s,a) = 0, \qquad E_t(s,a) = \gamma \lambda\, E_{t-1}(s,a) + \mathbf{1}(S_t = s,\ A_t = a)$$
$$\delta_t = R_{t+1} + \gamma\, Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)$$
$$Q(s,a) \leftarrow Q(s,a) + \alpha\, \delta_t\, E_t(s,a) \quad \forall s, a$$

- γλE: 매 스텝 모든 trace가 줄어듦 (recency)
- 𝟏(·): 지금 방문한 (s,a)에 +1 (frequency)
- δ_t = "방금 예상보다 얼마나 좋았나", E_t(s,a) = "그 결과에 (s,a)가 얼마나 책임이 있나" → **결과를 책임 비율대로 과거 행동들에 나눠준다**
- trace는 에피소드마다 0으로 초기화 (이전 에피소드 행동은 이번 결과에 책임 없음)

**Gridworld 예시:** 보상이 목표에서만 나올 때
- one-step Sarsa: 목표 직전 (s,a) **하나만** 업데이트
- Sarsa(λ=0.9): 지나온 **모든** (s,a)가 trace에 비례해 업데이트
- → λ는 "한 번의 경험에서 보상 정보를 얼마나 멀리 거꾸로 퍼뜨릴지" 정하는 손잡이

### 1.11 Off-policy: Importance Sampling

설정: 데이터 {S_1, A_1, R_2, …, S_T} ~ μ로 v_π 또는 q_π를 구하고 싶다. μ의 return을 그냥 평균내면 v_μ가 나온다.

off-policy가 중요한 이유(강의록):
- 사람이나 다른 에이전트를 보고 배우기
- 예전 정책으로 모은 경험 재사용
- **탐험하는 정책으로 행동하면서 최적(greedy) 정책을 배우기** ← 가장 중요
- 한 정책으로 행동하며 여러 정책을 동시에 배우기

**Importance sampling (일반):**
$$\mathbb{E}_{X \sim P}[f(X)] = \sum_X P(X) f(X) = \sum_X Q(X) \frac{P(X)}{Q(X)} f(X) = \mathbb{E}_{X \sim Q}\Big[\frac{P(X)}{Q(X)} f(X)\Big]$$

Q(X)/Q(X) = 1을 곱해 "Q에 대한 기댓값" 형태로 바꾼 것. Q에서 드물게 나오는데 P에서는 흔한 샘플에 큰 가중치. 조건: P(X) > 0인 곳에서 Q(X) > 0.

**Off-policy MC:**
$$G_t^{\pi/\mu} = \frac{\pi(A_t \mid S_t)}{\mu(A_t \mid S_t)} \frac{\pi(A_{t+1} \mid S_{t+1})}{\mu(A_{t+1} \mid S_{t+1})} \cdots \frac{\pi(A_T \mid S_T)}{\mu(A_T \mid S_T)}\, G_t$$
$$V(S_t) \leftarrow V(S_t) + \alpha\big(G_t^{\pi/\mu} - V(S_t)\big)$$

**왜 전이확률은 없나:** 궤적 확률 = ∏ π(A_k|S_k)·P(S_{k+1}|S_k,A_k). μ일 때도 P는 같으므로 비율을 내면 **P가 약분**된다. → 모델 없이 보정 가능.

$$\frac{\Pr(\text{궤적} \mid \pi)}{\Pr(\text{궤적} \mid \mu)} = \prod_k \frac{\pi(A_k \mid S_k)\, \mathcal{P}_{S_k S_{k+1}}^{A_k}}{\mu(A_k \mid S_k)\, \mathcal{P}_{S_k S_{k+1}}^{A_k}} = \prod_k \frac{\pi(A_k \mid S_k)}{\mu(A_k \mid S_k)}$$

> **[헷갈림] G_t는 보상의 "합"인데 가중치는 왜 "곱"인가?**
> **합과 곱은 서로 다른 것을 계산한다.**
> - 합: G_t는 궤적에서 받은 보상을 더한 **값** (IS 식의 f(X))
> - 곱: 가중치는 그 **궤적 전체가 일어날 확률**의 비율. 여러 사건이 연달아 모두 일어날 확률은 곱.
>
> **[내 표현, 확인됨]** "G_t는 각 step이 모두 일어났기 때문에 나온 값이고, 그 모든 일어남이 한 번에 일어난 경우 하나의 확률을 계산해야 해서 곱한다." → 정확함. 다듬으면 "G_t는 **하나의 궤적 전체**가 일어나야 나오는 값이라, 그 궤적 전체의 확률비가 필요하다."
>
> **[비유]** 동전 3번, 앞면 개수만큼 점수. "앞-뒤-앞"의 점수는 1+0+1 = 2(합), 이 결과가 나올 확률은 p(1−p)p(곱).
>
> 참고: 보상 R_{t+k}는 그 시점까지의 행동에만 영향받으므로 각 보상에 그 시점까지 비율만 곱해도 된다(per-decision IS). 슬라이드는 단순한 전체 곱 형태.

문제점:
- μ = 0인데 π > 0인 행동이 있으면 사용 불가
- **분산 폭발:** 비율을 에피소드 길이만큼 곱하므로 (예: 2^10 = 1024, 0.5^10 ≈ 0.001). 실제로 거의 쓸모없다.

**Off-policy TD:**
$$V(S_t) \leftarrow V(S_t) + \alpha\Big(\frac{\pi(A_t \mid S_t)}{\mu(A_t \mid S_t)}\big(R_{t+1} + \gamma V(S_{t+1})\big) - V(S_t)\Big)$$

- **비율 하나만:** V(S_{t+1})은 이미 "S_{t+1}부터 π를 따를 때의 가치" 추정이다. μ가 영향 준 건 **이번 행동 A_t 하나**뿐이고, R_{t+1}과 S_{t+1}은 그 결과라 target 전체에 곱한다.
- MC IS보다 분산이 훨씬 작고, 두 정책이 **한 스텝 안에서만** 비슷하면 된다.

**남는 불편함:** target으로 가장 원하는 건 greedy π다. greedy π는 argmax가 아닌 행동에 확률 0 → μ가 탐험하는 순간 비율 0이 되어 샘플이 버려진다. → "비율 없이 off-policy로 배울 수 없나?" → Q-learning.

### 1.12 Q-learning

다음 행동을 두 개로 분리한다.
- 실제로 할 다음 행동: A_{t+1} ~ μ(·|S_{t+1})
- 업데이트에 쓸 다음 행동: A' ~ π(·|S_{t+1}) (실행하지 않음, Q 표에서 조회만)

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\big(R_{t+1} + \gamma\, Q(S_{t+1}, A') - Q(S_t, A_t)\big)$$

**왜 importance sampling이 필요 없나:** target 안에 μ에서 샘플된 게 없다.
- A_t: μ가 골랐지만, 업데이트 대상이 Q(S_t, **A_t**)라서 행동이 이미 **조건으로 주어져** 있다. 어느 정책에서 나왔는지 무관.
- R_{t+1}, S_{t+1}: 환경이 정함.
- A': π로 우리가 직접 고름.

비교: off-policy TD(V)에서 비율이 필요했던 건 V(S_t)가 "S_t에서 π가 행동을 고를 때"의 평균이라 μ가 고른 A_t를 보정해야 했기 때문. **Q는 행동을 인자로 받아서 그 문제가 사라진다.** (V 대신 Q를 쓰는 이유가 하나 더 생김)

**Off-policy control with Q-learning:** 둘 다 같은 Q에서 만든다.
- target π: Q에 대해 **greedy**
- behaviour μ: Q에 대해 **ε-greedy**

π가 greedy이면 Q(S', argmax Q(S',·)) = max Q(S',·)이므로:

$$Q(S, A) \leftarrow Q(S, A) + \alpha\Big(R + \gamma \max_{a'} Q(S', a') - Q(S, A)\Big)$$

> **Theorem.** Q-learning control은 Q(s,a) → q*(s,a)로 수렴한다.
> **GLIE의 "극한에서 greedy"가 필요 없다.** target이 처음부터 greedy이므로 ε을 줄이지 않아도 된다. 모든 (s,a)를 계속 방문하기만 하면 된다.

```
Q(s,a) 임의 초기화, Q(terminal, ·) = 0
각 에피소드:
    S 초기화
    각 스텝:
        S에서 Q 기반 ε-greedy로 A 선택      # 매 루프에서 새로 뽑음
        A 실행, R, S' 관측
        Q(S,A) ← Q(S,A) + α[R + γ max_a' Q(S',a') − Q(S,A)]
        S ← S'
    S가 terminal이면 종료
```

Sarsa와 차이: Sarsa는 A'를 뽑아 **업데이트에 쓰고 그대로 실행**. Q-learning은 업데이트에 max를 쓰고, 다음 행동은 **다음 루프에서 따로** ε-greedy로 뽑는다. 둘이 연결되어 있지 않다.

**Cliff Walking 예시:** 아래쪽 가장자리가 절벽(−100, 출발점으로), 매 스텝 −1, ε = 0.1 고정.
- Q-learning: 절벽 **바로 옆** 최단 경로 학습 (greedy로만 움직이면 진짜 최적)
- Sarsa: 절벽에서 **떨어진** 안전한 길 학습
- 학습 중 실제 성적(에피소드당 보상)은 **Sarsa가 더 좋다.** Q-learning은 최적 경로를 알지만 실제로는 ε-greedy로 움직여서 가끔 떨어진다. Sarsa는 "나는 10%로 헛발 디딘다"를 가치에 반영.
- ε을 줄이면 둘 다 최적 경로로 수렴.

### 1.13 정리: DP와 TD의 대응

표기 $x \xleftarrow{\alpha} y$ = $x \leftarrow x + \alpha(y - x)$ ("x를 y 쪽으로 α만큼 이동")

| Bellman 식 | DP (full backup, 모델로 기댓값) | TD (sample backup) |
|---|---|---|
| v_π의 expectation 식 | Iterative policy evaluation: $V(s) \leftarrow \mathbb{E}[R + \gamma V(S') \mid s]$ | TD learning: $V(S) \xleftarrow{\alpha} R + \gamma V(S')$ |
| q_π의 expectation 식 | Q-policy iteration: $Q(s,a) \leftarrow \mathbb{E}[R + \gamma Q(S',A') \mid s,a]$ | **Sarsa**: $Q(S,A) \xleftarrow{\alpha} R + \gamma Q(S',A')$ |
| q*의 optimality 식 | Q-value iteration: $Q(s,a) \leftarrow \mathbb{E}[R + \gamma \max_{a'} Q(S',a') \mid s,a]$ | **Q-learning**: $Q(S,A) \xleftarrow{\alpha} R + \gamma \max_{a'} Q(S',a')$ |

- DP는 모델로 기댓값을 정확히 계산, TD는 샘플 하나로 대신하며 α만큼만 이동.
- **Sarsa = Bellman expectation 식의 샘플 버전, Q-learning = Bellman optimality 식의 샘플 버전.**
- on/off 차이는 식 수준에서 expectation(특정 π의 가치) vs optimality(max로 최선 가정)의 차이이기도 하다.

---

## 2. 비교 정리

### 2.1 세 control 알고리즘

|  | GLIE MC Control | Sarsa | Q-learning |
|---|---|---|---|
| on/off | on-policy | on-policy | off-policy |
| target | G_t (실제 return) | R + γQ(S',A') | R + γ max Q(S',a') |
| 업데이트 시점 | 에피소드 끝 | 매 스텝 | 매 스텝 |
| 행동 정책 | ε-greedy | ε-greedy | ε-greedy (μ) |
| 배우는 가치 | 따르는 ε-greedy 정책 | 따르는 ε-greedy 정책 | greedy(Q) → 결국 q* |
| q*로 가려면 | GLIE (ε → 0) | GLIE + Robbins-Monro | 모든 (s,a) 계속 방문 + Robbins-Monro |
| 대응 Bellman 식 | (expectation, 샘플 return) | expectation | optimality |

### 2.2 On-policy vs Off-policy (가장 오래 헷갈렸던 부분)

**[헷갈림의 원인]** 처음에는 "사람 시연 데이터 = off-policy"로만 이해했다. 그래서 on-policy가 어떤 경우인지 감이 안 왔다. "남의 데이터냐 내 데이터냐"로만 구분했기 때문이다. **자기 경험만 쓰는 경우에도 off-policy일 수 있다** (Q-learning).

**[명확해진 기준]** Sarsa와 Q-learning은 target의 다음 행동 자리 하나만 다르다.

$$\text{Sarsa:} \quad R + \gamma\, Q(S', \underbrace{A'}_{\text{실제로 다음에 할 행동}})$$
$$\text{Q-learning:} \quad R + \gamma\, Q(S', \underbrace{\arg\max_{a'} Q(S',a')}_{\text{실제로 할지와 무관한 greedy 행동}})$$

- **on (Sarsa):** 배우는 값 = "ε-greedy로 계속 행동하는 나"의 가치. 헛발 디딤까지 포함한 **실제 행동 그대로의 성적표**.
- **off (Q-learning):** 배우는 값 = "(현재 Q 기준) 최선만 하는 가상의 나"의 가치. 행동은 탐험용, 학습은 greedy용으로 분리.

**[내 최종 정리와 교정]**

| 내 표현 | 판정 | 정확한 버전 |
|---|---|---|
| "Q-learning에서 action을 만드는 건 μ지만, 학습상 μ의 역할은 없다. 그냥 탐험용 policy일 뿐." | 대체로 맞음 | target 계산에는 μ가 전혀 안 들어간다. 다만 μ는 **어느 (s,a) 칸이 얼마나 자주 업데이트될지**를 정한다. "값이 어디로 가는지"는 안 정하고 "어느 칸이 배워지는지"를 정한다. 그래서 μ가 모든 행동을 계속 시도해야 q*로 수렴한다. |
| "업데이트 방향은 max Q(s, a')를 향한다." | 기호 교정 | **다음 상태** s'에서의 R + γ max_a' Q(s', a')를 향한다. "ε-greedy가 아니라 greedy를 향한 방향"이라는 의미는 정확. |
| "Sarsa는 모든 action을 다 가는 방식에서 출발한 게 아니라서 GLIE로 보정해야 한다." | 절반만 맞음 | 모든 행동 방문은 ε-greedy로 이미 해결된다(Q-learning도 같은 ε-greedy). Sarsa가 GLIE를 **추가로** 필요로 하는 진짜 이유는 **자기가 따르는 ε-greedy 정책의 가치를 배우기 때문**이다. ε 고정이면 최선의 ε-greedy 정책에서 멈춘다. GLIE 두 조건 중 Q-learning에 필요 없는 건 "극한에서 greedy" 쪽이다. |
| "Sarsa는 ε-greedy 정책을 학습하며 최종적으로 greedy로 수렴하는 것을 목표로 한다." | 맞음 | |
| "Q-learning은 처음부터 ε-greedy에서는 행동 sampling만 하고, 학습은 greedy 정책을 학습한다." | 맞음 | |

#### 강의 후 추가 질문으로 정리된 것 (on/off-policy 심화)

**(1) 엄밀한 판별 기준**
> 업데이트 target이 (기댓값으로) 추정하는 가치가 **데이터를 만든 정책 μ 자신의 가치**면 on, **다른 정책 π의 가치**면 off.

판별 요령: target 안에 μ가 뽑은 **이후** 행동(A_t는 Q의 조건이라 제외)이 보정 없이 들어 있으면 기댓값이 자동으로 μ의 가치가 된다 → on. 보정(IS)하거나 대체(max)하면 → off.

| 방법 | target 안의 μ가 뽑은 이후 행동 | 처리 | 추정하는 가치 | 분류 |
|---|---|---|---|---|
| GLIE MC | A_{t+1}, … 전부 | 그대로 | q_μ (μ = π_k) | on |
| Sarsa | A' | 그대로 | q_μ | on |
| n-step Sarsa, Sarsa(λ) | A_{t+1}, …, A_{t+n} | 그대로 | q_μ | on |
| Off-policy MC | A_t, A_{t+1}, … | 비율 곱으로 **보정** | v_π | off |
| Off-policy TD | A_t (V라서 조건 아님) | 비율 하나로 **보정** | v_π | off |
| Q-learning | 없음 | max로 **대체** | greedy(Q)의 가치 → q* | off |

μ의 데이터로 π의 가치를 배우는 방법은 두 가지뿐: **보정**(importance sampling) 또는 **대체**(다음 행동을 뽑지 않고 π로 계산: Q-learning, Expected Sarsa).

참고 (Sutton & Barto의 Expected Sarsa): target = R + γ ∑ π(a'|S') Q(S',a'). π = ε-greedy(=μ)면 on, π = greedy면 max가 되어 Q-learning(off). 하나의 식에서 π만 바꾸면 on/off가 갈린다.

**(2) 정의는 MECE, 실제는 스펙트럼**
- **[헷갈림]** "on-policy에서도 관점에 따라 정책을 다르게 둔다고 볼 수 있지 않나?" → 맞다. Sarsa도 A'를 뽑은 뒤 Q가 바뀌어 다음 정책은 데이터 정책과 엄밀히는 조금 다르다. GLIE MC도 여러 정책의 return이 섞인다.
- 그래서 정의(위 판별 기준)로는 MECE지만, 실제 알고리즘은 "데이터를 얼마나 오래된 정책에서 가져오나"의 스펙트럼 위에 있다: Sarsa(한 스텝 전, 무시) → PPO(조금 전, IS 비율 + clip으로 보정, "거의 on") → DQN(replay buffer, 완전 off).

**(3) [교정] "주체"는 에이전트가 아니라 정책**
- **[헷갈림]** "off-policy는 항상 다른 주체의 시연 데이터가 필요한가?" → 아니다.
- **에이전트** = 환경에서 움직이는 몸(하나), **정책** = 행동을 고르는 방식(여러 개 가능). on/off는 **정책** 기준이다.
- Q-learning: 같은 몸이 ε-greedy로 움직이고(실제의 나, μ), 배우는 건 greedy(가상의 나, π). 정책 기준으로는 다른 주체가 맞다.
- 결론: off-policy에는 **다른 정책**의 데이터가 필요하지만, **다른 에이전트**의 데이터는 필요 없다. 데이터 출처는 탐험하는 나 자신, 예전의 나(replay buffer), 다른 사람(시연) 모두 가능.
- **off-policy는 π가 한 번도 실제로 행동하지 않아도 그 가치를 배울 수 있다.** 조건 두 가지: (a) "s'에서 π라면 뭘 할까?"를 **계산**할 수 있어야 하고, (b) μ의 데이터가 π가 고를 행동들을 **덮어야** 한다(coverage). 최적 정책을 미리 알 필요는 없다.

**(4) [교정] 데이터 정책도, target 정책도 처음엔 최적이 아니다**
- on-policy에서 데이터 정책은 최적이 아니다. 평가 → 개선을 반복하며 데이터 정책 자체가 좋아지고, GLIE(ε → 0)면 데이터 정책 자체가 π*가 된다. ε 고정이면 최선의 ε-greedy에서 멈춘다.
- Q-learning의 target policy도 처음엔 최적이 아니다(현재 Q에 대한 greedy일 뿐). **최적인 건 target policy가 아니라 target이 따르는 식(Bellman optimality)**이다. 반복 적용하면 Q와 greedy(Q)가 함께 좋아져 q*, π*에 도달한다. Lecture 3의 value iteration의 샘플 버전.

| | target 기반 식 | 반복하면 가는 곳 |
|---|---|---|
| Sarsa | q_μ의 Bellman expectation | q_μ (μ가 좋아져야 q*) |
| Q-learning | Bellman optimality | q* |

- on: "**내가 최적이 되어야** 최적의 가치를 안다". Q-learning: "**내가 끝까지 ε-greedy여도** 최적의 가치를 배운다".
- 이건 off-policy 일반이 아니라 Q-learning(off-policy **control**)의 성질이다. IS로 고정된 아무 π를 평가하는 것도 off-policy다.

**(5) Q-learning에서 업데이트된 "정책"은 무엇을 대체하나?**
- 정책은 따로 저장되지 않는다. 저장하는 건 **Q 표 하나**이고, π = greedy(Q), μ = ε-greedy(Q)는 매 순간 Q에서 즉석으로 만들어진다.
- Q가 바뀌면 **두 정책이 동시에** 바뀐다. 하나가 다른 하나를 대체하지 않는다. 배포 시에는 greedy(Q)를 쓴다(탐험 끄기).
- μ가 고정된 경우(사람 로그)에는 π만 바뀐다.

**(5-1) on-policy는 replay buffer를 안 쓰나? → 기본적으로 안 쓴다**
- replay buffer = **예전 정책들**이 만든 데이터. 꺼내 쓰는 순간 행동한 정책(예전의 나) ≠ 질의하는 정책(지금의 나) → replay buffer를 쓰는 것 자체가 off-policy 상황을 만든다.
- **Sarsa + replay buffer가 틀린 이유:** 저장된 (S, A, R, S', A')의 A'는 예전 정책이 고른 행동이다. R + γQ(S',A')는 예전 정책의 가치를 추정하게 된다.
- **Q-learning + replay buffer가 괜찮은 이유:** (S, A, R, S')만 저장하면 된다. 다음 행동은 꺼낼 때마다 **지금 Q로** max를 계산하므로, 데이터를 언제 누가 모았는지가 target에 영향을 주지 않는다. → DQN의 experience replay (Lecture 6).
- **on-policy가 대신 쓰는 것: rollout buffer.** 현재 정책으로 모으고 → 업데이트에 쓰고 → **버린다** (PPO는 (2)처럼 몇 번 재사용하며 보정). 그래서 on은 **샘플 효율이 낮고**, off는 재사용해서 **높다.**

**(6) off-policy가 항상 좋은가? → 아니다**
- **학습 중 성적/안전:** Q-learning은 "탐험 안 하면" 최적인 경로를 배우지만 실제로는 ε-greedy로 움직여 손해를 본다 (Cliff Walking).
- **불안정성:** off-policy + bootstrapping + 함수 근사 = "deadly triad", 발산 가능 (Lecture 6). DQN의 replay buffer/target network가 이를 완화.
- **coverage:** μ가 안 해본 행동은 배울 수 없는데 max가 그 엉터리 값을 고를 수 있다. 데이터가 고정된 **offline RL**(off-policy의 특수 상황, 추가 상호작용 불가)에서 특히 심각.
- **max의 과대평가 편향:** 노이즈 섞인 추정값 중 최댓값을 계속 골라 체계적으로 과대평가 → Double Q-learning (Silver 강의 범위 밖).
- 실제로는 둘 다 쓴다: DQN, SAC (off) / PPO (on, 함수 근사에서 안정적).

**(7) 최종 직관: 출근길 기록 비유**
매일 출근하며 시간을 기록한다. 대부분 아는 길, 가끔(10%) 새 골목으로 빠진다.
- **질문 A (on):** "내가 평소처럼(골목으로 빠지는 습관 포함) 가면 얼마나 걸리나?" → 기록을 그냥 평균하면 답.
- **질문 B (off):** "골목으로 안 빠지고 (지금 아는 한) 최선의 길로만 가면?" → 그렇게 간 날이 없으니 기록을 **번역**해야 한다. 재가중(IS) 또는 갈림길에서 끊어 읽고 그 뒤는 "거기서부터 최선이면 걸리는 시간"을 표에서 꺼내 붙이기(Q-learning).
- Cliff Walking: A의 답은 "헛발 디디니 돌아가자"(Sarsa), B의 답은 "헛발 안 디디면 절벽 길이 최단"(Q-learning). 둘 다 맞다. **질문이 다를 뿐**이다.

> **on-policy: 기록의 주인 = 질문의 대상 → 기록을 그대로 쓰면 답.**
> **off-policy: 기록의 주인 ≠ 질문의 대상 → 기록을 번역해야 답.**
> 기록의 주인 = behaviour policy μ = **행동하는 정책**, 질문의 대상 = target policy π = **질의하는 정책**.

**(8) [헷갈림] "target", "최적"이 자꾸 ground truth처럼 읽힌다**
RL에서 "target"은 두 가지 뜻으로 쓰이고, **둘 다 ground truth가 아니다.** ground truth에 해당하는 건 π*, q* 하나뿐이다.

| 용어 | 뜻 | ML로 치면 | 알고 있나? |
|---|---|---|---|
| **최적** π*, q* | 진짜 최선의 정책과 가치 | ground truth (신만 아는 정답) | 모름. 수렴하면 도달하는 곳 |
| **target policy** π | 가치를 묻고 있는 정책 (평가 대상) | 지금 어떤 함수에 대해 학습하나 | 앎. 우리가 정한 것 |
| **TD target** R + γ max Q(S',a') | 이번 업데이트의 라벨 | 모델이 스스로 만든 **임시 라벨** (pseudo-label에 가까움) | 앎. 계산한 것, 틀릴 수 있음 |

- target policy는 "목표 정책"이 아니라 **"질의하는 정책"**으로 읽는다. Q-learning에서는 greedy(현재 Q) = **현재 최선의 추측**.
- TD target은 실제 정보(R) 한 조각 + 내 현재 추정(Q)이 섞인 라벨이다. Q가 바뀌면 라벨도 바뀐다(moving target, bootstrapping).
- greedy, max, "최선"에는 항상 **"현재 Q 기준으로"**가 생략되어 있다고 읽는다.

### 2.3 V vs Q

|  | V(s) | Q(s,a) |
|---|---|---|
| 정의 | E[G_t \| S_t = s] | E[G_t \| S_t = s, A_t = a] |
| 묶는 기준 | 상태 | 상태 + 행동 (더 세밀) |
| 행동 선택에 쓰려면 | 모델 P, R 필요 | argmax만 하면 됨 |
| 상대를 만들려면 | V → Q: 모델 필요 | Q → V: π만 있으면 됨 |
| off-policy에서 | μ가 고른 A_t 보정 필요(IS) | A_t가 조건이라 보정 불필요 |
| 저장 크기 | \|S\| | \|S\|×\|A\| |

### 2.4 이론적 정의 vs 실제 계산·구현

| 주제 | 이론 (수렴 보장용) | 실제 |
|---|---|---|
| ε | GLIE: ε_k = 1/k처럼 0으로 감소 | 고정 ε(예: 0.1)이나 일정 값까지만 감소도 흔함 |
| step-size α | Robbins-Monro: α_t = 1/t 등 | 고정 α(예: 0.1, 0.5). 수렴 보장은 포기하지만 환경 변화를 따라갈 수 있음 |
| MC 평가 | Q = q_π까지 완전 평가 후 개선 | 에피소드마다 Q ≈ q_π, 바로 개선 |
| λ-return | forward view: 미래 전체 필요 | backward view (eligibility trace): 매 스텝 온라인 |
| Policy improvement | "개선 단계" | Sarsa/Q-learning에서는 따로 없음. 정책 = Q에 대한 ε-greedy라 Q가 바뀌면 자동 개선 |
| Q 저장 | 표 (tabular) | 큰/연속 공간은 함수 근사 (Lecture 6), 연속 행동은 policy gradient (Lecture 7) |
| Lecture 3 개선 | 수식상 q_π를 거침 | q를 저장하지 않고 즉석 계산 |

---

## 3. 이해를 도운 비유와 직관

| 비유 / 직관 | 무엇을 이해하게 했나 | 주의점 |
|---|---|---|
| **정책이 곧 데이터 수집기** | DP에는 없던 exploration 문제가 왜 생기는지. greedy improvement가 왜 위험한지. on-policy가 왜 계속 새 데이터를 모아야 하는지. | |
| **반 평균 vs 공부법별 평균** (V vs Q) | 둘 다 G_t의 평균이지만 Q가 더 잘게 나눈 것. 가중평균하면 V. | |
| **문 두 개** | 한 번 운 나쁜 결과로 영원히 안 가보는 greedy의 문제 | |
| **max ≥ 가중평균** | ε-greedy 개선 정리의 핵심 트릭 | 가중치가 확률분포(0 이상, 합 1)일 때만 성립 |
| **동전 점수(합) vs 확률(곱)** | IS에서 return은 합, 가중치는 곱인 이유 | |
| **"G_t는 모든 step이 일어난 경우 하나"** (내 표현) | 궤적 전체의 확률비가 필요한 이유 | "궤적 하나 전체가 일어날 확률"로 말하면 정확 |
| **출근길 기록**: 기록의 주인 vs 질문의 대상 | on/off의 직관적 차이, cliff walking 결과 (2.2 (7)) | 주인/대상은 에이전트가 아니라 **정책** |
| **μ는 탐험용 policy일 뿐** (내 표현) | Q-learning에서 μ가 target에 안 들어간다는 점 | μ는 "어느 칸이 업데이트되는지"는 정한다 |
| **λ = 보상 정보를 거꾸로 퍼뜨리는 거리 손잡이** | Sarsa(λ) gridworld 예시 | |
| **δ = 결과, E = 책임 비율** | backward view 업데이트의 의미 | |
| **distribution shift** (ML 언어) | behaviour/target 구분이 왜 필요한지 | IS는 그 보정 도구 |

---

## 4. 전체 흐름 (복습 순서)

```
[Lecture 3 GPI] 평가 + greedy 개선
        │  평가를 MC로 바꾸자
        ▼
문제 1: V로는 모델 없이 argmax 불가
        │  → Q를 직접 추정 (Q는 one-step lookahead를 품음)
        ▼
문제 2: greedy 개선 → 탐험 멈춤 (정책 = 데이터 수집기)
        │  → ε-greedy (+ 개선 정리: max ≥ 가중평균)
        ▼
MC Control: 에피소드마다 평가·개선
        │  ε 고정이면 "최선의 ε-greedy"에서 멈춤
        │  → GLIE (ε_k = 1/k): 무한 탐험 + 극한에서 greedy
        ▼
Sarsa: 평가를 TD로 → 매 스텝, 온라인
        │  수렴: GLIE + Robbins-Monro
        ▼
n-step Sarsa → Sarsa(λ): forward(이론) / backward + trace(구현)
        │
        │  여기까지 on-policy: "따르는 ε-greedy 자신"의 가치
        │  그런데 "탐험하며 행동, 최적 정책을 학습"하고 싶다
        ▼
Off-policy: μ로 행동, π를 학습
        │  IS: 비율 곱으로 분포 보정 (P는 약분)
        │  MC는 비율 T개 → 분산 폭발 / TD는 1개 → 낫다
        │  그래도 greedy π면 비율 0 → 샘플 버려짐
        ▼
Q-learning: Q는 A_t를 조건으로 받고 A'는 직접 고름 → IS 불필요
        │  target = R + γ max Q(S',·)  (Bellman optimality의 샘플 버전)
        │  ε 줄일 필요 없음
        ▼
DP ↔ TD 대응표: TD / Sarsa / Q-learning
```

복습할 때 추천 순서:
1. 0장 표와 "새 문제 세 가지"를 먼저 본다.
2. 1.4(V→Q) → 1.5(V와 Q 관계)를 한 묶음으로 본다.
3. 1.6(정책 = 데이터 수집기) → 1.7(ε-greedy) → 1.8(GLIE)을 "탐험 문제" 한 묶음으로 본다.
4. 1.9 Sarsa 식을 Lecture 4 TD(0)와 나란히 써본다.
5. 2.2의 Sarsa / Q-learning target 두 줄을 보고 on/off 기준을 말로 설명해 본다.
6. 1.13 대응표로 마무리한다.

---

## 최종 Remind (1~2분)

- **Lecture 5 = Lecture 3의 GPI + Lecture 4의 MC/TD.** 새로운 건 model-free라서 생긴 문제 세 가지뿐.
- **문제 1, V → Q:** V로 행동을 고르려면 P, R이 필요하다. Q는 one-step lookahead를 품고 있어서 argmax만 하면 된다. V와 Q는 둘 다 G_t의 평균이고, Q가 행동별로 더 잘게 나눈 것이다 (v = ∑ π q).
- **문제 2, 탐험:** 정책이 곧 데이터 수집기라 greedy만 하면 안 가본 행동을 영원히 모른다. → ε-greedy (greedy 확률 ε/m + 1 − ε). ε-greedy 개선도 개선이 보장된다 (max ≥ 가중평균).
- **GLIE:** on-policy는 자기 ε-greedy 정책의 가치를 배우므로, q*로 가려면 무한 탐험 + 극한에서 greedy (ε_k = 1/k).
- **Sarsa:** Q(S,A) ← Q(S,A) + α(R + γQ(S',A') − Q(S,A)). TD(0)를 Q로 옮긴 것. Q(S',A')는 V(S')의 샘플. 수렴은 GLIE + Robbins-Monro (∑α = ∞, ∑α² < ∞).
- **Sarsa(λ):** forward = 모든 n-step의 λ 가중평균(이론), backward = eligibility trace로 δ를 책임 비율대로 분배(구현).
- **Importance sampling:** 분포 보정 가중치 π/μ. 궤적 확률에서 P는 약분된다. return은 합, 가중치는 곱(궤적 전체 확률). MC는 분산 폭발, TD는 비율 하나라 낫다.
- **Q-learning:** Q(S,A) ← Q(S,A) + α(R + γ max_a' Q(S',a') − Q(S,A)). Q가 행동을 조건으로 받고 A'는 직접 고르니 IS 불필요. μ는 어느 칸이 업데이트될지만 정한다. ε을 줄이지 않아도 q*로 수렴. 최적인 건 target 정책이 아니라 target이 따르는 **식**(Bellman optimality).
- **대응표:** TD ↔ policy evaluation, Sarsa ↔ Bellman expectation(q_π), Q-learning ↔ Bellman optimality(q*).
- **On vs Off:** 행동하는 정책(기록의 주인) = 질의하는 정책(질문의 대상)이면 on, 다르면 off. "주체"는 에이전트가 아니라 **정책**이라 내가 직접 모은 데이터로도 off가 된다. Cliff walking: Sarsa는 헛발까지 고려한 안전한 길, Q-learning은 절벽 옆 최단 경로.
- **용어 주의:** ground truth는 π*, q*뿐. target policy = 질의하는 정책(현재 최선의 추측), TD target = 스스로 만든 임시 라벨.
- **replay buffer와 trade-off:** 예전 정책 데이터라 off-policy에서만 쓴다 → off가 샘플 효율은 높지만, 학습 중 손해(Cliff), 함수 근사에서 불안정, coverage, max 과대평가라는 대가가 있다.
