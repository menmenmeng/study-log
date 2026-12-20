# Logit, Cross Entropy, MLE

Softmax를 사용하는 다중 분류에서 정답이 하나인 경우를 가정한다.

## 1. Logit은 클래스별 점수다

Logit $z_k$는 Softmax 직전의 실수값이다. **두 Logit의 차이**가 두 클래스의 예측 확률 비율을 결정한다.

$$
p_k=\frac{e^{z_k}}{\sum_j e^{z_j}}, \qquad z_A-z_B=\ln\frac{p_A}{p_B}
$$

A의 Logit이 B보다 1 크면 A의 예측 확률은 B의 약 2.72배다. 모든 Logit에 같은 값을 더해도 확률은 그대로다.

## 2. Cross Entropy는 정답 확률에 음의 로그를 취한 값이다

정답이 One-hot 벡터 $y$이고 정답 클래스가 $c$라면

$$
L=-\sum_k y_k\ln p_k=-\ln p_c
$$

정답이 A일 때 예측 확률이 (0.7, 0.2, 0.1)이든 (0.7, 0.1, 0.2)이든 손실은 약 0.357이다.

**손실값은 정답 확률 하나로 결정되지만, 그 확률을 계산할 때는 모든 Logit이 쓰인다.** 따라서 오답 클래스에도 Gradient가 전달된다.

$$
\frac{\partial L}{\partial z_k}=p_k-y_k
$$

### 샘플 하나에서 전체 데이터로

모델이 $i$번째 샘플의 실제 정답 클래스에 부여한 확률을 $q_i$라고 하자. 각 샘플의 Cross Entropy는 $L_i=-\ln q_i$다.

**각 샘플의 정답 확률을 모두 곱한 뒤 음의 로그를 취하면, 샘플별 Cross Entropy를 더한 값과 같다.**

$$
-\ln(q_1 q_2 \cdots q_N)
= -\sum_{i=1}^{N}\ln q_i
= \sum_{i=1}^{N}L_i
$$

예를 들어 정답 확률이 각각 0.7, 0.5, 0.1이면 곱은 0.035다. 로그를 취하면 $\ln(0.035)\approx -3.352$이고, 부호를 바꾸면 Cross Entropy의 합은 약 3.352다. 평균은 이를 3으로 나눈 약 1.117이다.

## 3. MLE는 전체 데이터의 정답 확률 곱을 최대화한다

입력이 주어졌을 때 샘플들의 정답 레이블이 서로 독립이라고 가정하면, 2번에서 계산한 정답 확률의 곱이 파라미터 $w$에 대한 우도(Likelihood)다.

$$
\mathcal L(w)=\prod_{i=1}^{N}q_i(w)
$$

MLE는 이 우도를 최대화하는 $w$를 찾는다. 로그는 증가함수이므로 로그우도를 최대화해도 최적해는 같다. 여기에 음수를 붙이면 최소화 문제가 된다.

$$
\arg\max_w \mathcal L(w)
=\arg\max_w \ln\mathcal L(w)
=\arg\min_w \sum_{i=1}^{N} L_i(w)
$$

**따라서 이 분류 문제에서 MLE와 전체 샘플의 Cross Entropy 합 또는 평균을 최소화하는 것은 같은 최적해를 갖는다.**
