# 멀티모달 학습 — 추가 인사이트 및 미해결 개념

> 범위: Flow Matching / Rectified Flow, Video Models (현재까지의 Q&A)  
> 목적: 추후 응용할 아이디어와 다시 공부할 질문만 보관. 강의 전체 요약은 제외.

## 1. 응용 가능한 인사이트

### 1. 생성모델을 학습 기반 난수 생성기로 이해하기
- **출처:** Flow Matching 강의안 p.6~15 (source→target distribution, flow); 복습 Q&A에서 **“일반 난수 생성기로 Uniform/Normal 분포를 만드는 것과 동일한 구조 아닌가?”**라고 연결한 아이디어.
- **핵심:** 쉬운 분포에서 샘플링한 난수를 학습된 변환으로 목표 데이터 분포에 대응시킨다.
- **응용 관점:** 이미지 외에 로봇 Action, 궤적, 시계열 등 샘플 분포를 학습해야 하는 문제에도 같은 발상을 적용할 수 있다.
- **확인한 결론:** 수학적으로 분포를 변환해 샘플링한다는 원리는 동일하다. 생성모델은 알 수 없는 데이터 분포를 위한 변환을 학습한다. **상태: 이해 완료.**

### 2. 입력 Gradient를 학습 외의 제어 신호로 활용하기
- **출처:** Flow Matching 강의안 p.29 (Classifier Guidance); 복습 Q&A에서 **“Backprop에서 dL/dx는 중간값인데 생성모델에서는 중요한 산출물이 되는 것 아닌가?”**라고 질문하면서 도출.
- **핵심:** `∇θ L`은 파라미터 학습에, `∇x L`은 입력의 수정 방향을 결정하는 데 활용할 수 있다.
- **응용 관점:** Classifier Guidance, 입력 최적화, adversarial example, feature visualization.
- **확인한 결론:** Classifier Guidance는 학습된 분류기를 고정하고 `∇x log p(y|x)`를 계산해 생성 방향을 보정한다. 정답 클래스 CE의 `−∇x L`과 같은 방향이다. **상태: 이해 완료.** Gradient는 국소적인 방향이며 결과의 자연스러움은 보장하지 않는다.

### 3. Batch 외부 정보를 Loss에 활용하기
- **출처:** Video Models 강의안 p.12 (HARIVO Contrastive Loss), **9월 21일 녹취록**의 이전 Iteration Feature 저장·재사용 설명; 복습 Q&A에서 **“현재 Batch와 무관한 이전 데이터가 현재 Batch의 Loss에 영향을 주는 건가?”**라고 질문.
- **핵심:** 이전 Batch에서 추출한 Feature를 저장해, 현재 Batch의 Contrastive Loss에 고정된 비교 대상으로 넣을 수 있다.
- **응용 관점:** Memory Bank, Feature Queue, Prototype 기반 학습.
- **확인한 결론:** 과거 Feature는 Loss 값과 현재 Gradient에 영향을 주지만, 과거 계산 그래프까지 역전파하지는 않는다. HARIVO는 다른 비디오의 Negative Feature를 Queue에 저장하고 매 Step 갱신한다(원 논문 §3.4). **상태: 이해 완료.**

### 4. Feature 재사용 시 최신성 문제
- **출처:** **바로 위 3번의 HARIVO Contrastive Loss를 논의하다 나온 후속 질문**. Video Models 강의안 p.12 자체의 명시적 주장이라기보다, **“이전 모델에서 만든 B·C Feature를 업데이트된 모델에서 만든 A Feature와 비교해도 되는가?”**라는 질문에서 도출한 일반적인 Memory Bank의 문제.
- **핵심:** 과거 모델의 Feature와 현재 모델의 Feature는 표현 공간이 다를 수 있다(**Stale Feature**).
- **HARIVO의 실제 대응:** 다른 비디오의 Negative Feature를 Queue에 저장하고 **매 Step, 직전에 사용한 Positive Pair로 갱신**한다(원 논문 §3.4). 그러나 **Stale Feature를 별도로 보정하는 기법이나 해결 여부를 명시적으로 제시하지 않는다.** Queue 갱신은 오래된 표본을 교체하는 운영 방식이지, 표현 공간 불일치의 완전한 해결책이 아니다.
- **다른 연구의 대응(별개):** Queue 크기/보관 기간 조절, Momentum Encoder 등의 접근이 있지만 **HARIVO가 Momentum Encoder를 사용한 것으로 확인된 것은 아니다.**
- **상태:** 문제 제기는 유효하며 **HARIVO 내 완전한 해결은 확인되지 않음**. 논문이 문제를 의도적으로 사소하게 여겼는지는 알 수 없음.
- **논문:** [HARIVO, ECCV 2024 — §3.4 Decoupled contrastive loss on h-space](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06938.pdf)

### 5. Regularization은 목표 자체가 아니라 제약이다
- **출처:** Video Models 강의안 p.10~11 (Regularization / 인접 프레임 Self-Attention Map Smoothness); 복습 Q&A에서 **“그대로 최적화하면 모든 프레임의 Attention Map이 같아지지 않나?”**라는 문제 제기.
- **핵심:** 인접 프레임 Attention Map의 차이를 줄이는 Loss만 최적화하면 모든 Map이 같아지는 퇴화해도 가능하다.
- **확인한 결론:** HARIVO는 Smoothness Loss를 단독 최적화하지 않고 Denoising 등과 가중합한다. 너무 강한 제약은 필요한 움직임까지 억제할 수 있다. **상태: 개념 이해 완료, 최적 가중치 선택 방법은 별도 분석하지 않음.**

### 6. 아키텍처는 표현 능력과 계산 비용의 선택이다
- **출처:** Video Models 강의안 p.16, p.20 (Factorized vs Full 3D Attention); 복습 Q&A에서 **“둘 다 공간·시간을 처리하는데 왜 대각선 Motion을 반영할 수 없다고 하나? CNN/Transformer의 설계 선택과 같은 맥락인가?”**라고 질문.
- **핵심:** Factorized Attention도 시공간 움직임을 간접적으로 학습할 수 있다. Full 3D Attention은 시공간적으로 떨어진 토큰을 직접 연결하는 대신 비용이 크다.
- **확인한 결론:** 새로운 아키텍처의 가치는 단순히 ‘가능/불가능’이 아니라 직접 모델링하는 관계, Inductive Bias, 비용의 차이로 평가한다. **상태: 이해 완료.**

## 2. 이해를 보류한 개념

| 개념 | 다시 확인할 질문 | 보류한 이유/상태 |
|---|---|---|
| **Flow Matching의 ODE 역방향 적분** (Flow Matching 강의안 p.51~53, Real Pair 관련 Q&A) | 학습한 동일 Velocity Field로 왜 `이미지 → source 측 지점`을 계산할 수 있는가? 수치적 역적분과 일반적인 신경망 역함수는 무엇이 다른가? | 수학적 작동 원리는 이해를 보류. Real Pair의 개념만 파악함. |
| **Causal Video VAE의 정확한 시간 참조 범위** (Video Models p.19, 4-frame 묶음 관련 Q&A) | 4프레임을 하나의 Latent로 만들 때 구간 내부의 미래 프레임 참조도 금지되는가, 아니면 Latent 구간 간 참조만 제한하는가? | 강의안의 그림과 문구만으로 특정 구현의 세부 참조 범위를 확정하지 않음. |
| **Wan-Move의 Latent 좌표·Feature 대응 세부 구현** (Video Models p.37~39, 코끼리 코끝 Feature 관련 Q&A) | 원본 Point 좌표를 압축된 VAE Latent의 어느 Feature에 대응시키며, 보간·복사·겹침은 어떻게 처리하는가? | 좌표를 해상도에 맞춰 대응시키고 별도 Condition Tensor에 배치한다는 수준까지만 이해함. |
| **Camera Encoding의 3D Geometry** (Video Models p.41 관련 Q&A) | Plücker Ray, PRoPE, Relative Ray Encoding이 각각 무엇을 계산하고 어떻게 다른가? | 강의에서도 상세 수학은 생략. 현재는 절대/상대 카메라 조건 구분까지만 학습함. |

---

**복습 원칙:** 위 인사이트는 다른 프로젝트에 적용할 때 다시 검토하고, 미해결 개념은 실제 필요가 생겼을 때 원 강의안·논문·구현을 확인한다.
