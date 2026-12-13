# Lecture 5 — Physical AI: 개인 인사이트 및 미해결 개념

> **기록 원칙:** 사용자가 학습 도중 **명시적으로 인사이트로 지정했거나 좋다고 평가한 활용 관점만** 기록한다. 강의 핵심 개념과 일반적인 질문의 답변은 `lecture5_physical_ai_remind.md`에 기록한다. 근거 없는 개인 인사이트나 미해결 항목은 임의로 추가하지 않는다.
>
> **출처:** `멀티모달및비디오 physical ai.pdf`, `1026_physical_ai.txt`, 학습 중 대화.

## 개인 인사이트

### Insight 1. Conditioning을 위한 Cross-Attention / Token Concatenation 재활용

- **출처:** 5강 p.9 (UniPi First Frame Conditioning); 2강 Video Models p.21 (Axis 3: Conditioning).
- **사용자 표현:** “Cross-attention / token의 concat 등 multimodal하거나 conditioning을 주고 싶을 때 사용가능한 인사이트.”
- **개념:** 새로운 이미지·텍스트·구조·제어 조건을 생성 모델에 반영할 때, Noisy Generation Token과 Condition Token을 결합하는 **Token Concatenation**, 또는 현재 생성 Token이 Condition의 K/V를 참조하는 **Cross-Attention** 설계를 검토할 수 있다.
- **실무 적용:** 기존 Video/Flow/Diffusion Model에 입력 모달리티나 Control Signal을 추가하려는 설계에 적용 가능.
- **추가로 확인한 점:** Conditional Diffusion/Flow Matching은 여러 Denoising Step에서 **동일 Condition을 반복 참조**할 수 있다. Condition Encoding 재계산이 매번 필수인 것은 아니다.
- **경계:** UniPi의 First Frame Tiling이 어떤 구체적인 Tensor 결합 방식을 채택했는지는 강의 p.9 그림만으로 확정하지 않는다.

### Insight 2. 단일 모델이 어렵다면 특화된 여러 모델을 연결한다

- **출처:** 5강 p.8–10 (UniPi Coarse-to-Fine Video Generation).
- **사용자 표현:** “단일 모델로 어려우면 여러 모델의 능력을 결합해서 사용하는 방안도 고려하기.”
- **개념:** 전체 문제를 서로 다른 모델이 잘 수행하도록 나누고, 한 모델의 출력을 다음 모델의 조건으로 활용한다.
- **예:** Coarse Video Model은 장기적인 목표 상태 시퀀스를 생성하고, Temporal Super-Resolution Model은 중간 프레임을 생성한다. 또한 UniPi에서는 Video Model + IDM으로 계획과 실행 명령 생성을 분리한다.
- **실무 활용:** 서로 다른 시간 해상도, 출력 형식, 제어 정밀도 등 상충하는 목표를 단일 모델에 강요하지 않고 **구성 요소의 전문화와 결합**을 검토한다.

### Insight 3. 사전학습된 Feature Extractor로 생성 데이터 품질을 정량 평가한다

- **출처:** 5강 p.17–18 (Real-world Transfer / Pretraining 관련 학습 확장), p.34 (PhysWorld의 Usable Videos).
- **사용자 요청:** “FID, FVD, CLIPScore 상세적으로 어떤 방식으로 점수를 내는지 알려줘. 인사이트 등으로 사용가능할것같아.”
- **개념:** 픽셀 단위 GT 비교가 곤란할 때 사전학습 모델의 Feature를 사용하여 다른 측면의 품질을 수치화한다.
  - **FID:** 실제/생성 이미지 집합의 Inception Feature 평균·공분산 거리를 비교.
  - **FVD:** 실제/생성 영상 집합의 시공간 Feature 분포를 비교.
  - **CLIPScore:** 이미지 Feature와 목표 텍스트 Feature의 의미적 유사도를 비교.
  - **Task-specific Metric:** 물체 Pose 추출 가능성, 물리적 타당성, Action 보존, 실제 성공률 등의 개별 평가 기준을 추가.
- **실무 적용:** 생성 영상·V2V 증강·시뮬레이션 데이터 품질 파이프라인에서 **시각적 분포 / 조건 충족 / 실제 사용 가능성**을 별개 지표로 관리한다.
- **표본 수 주의:** FID/FVD는 집합 수준 통계량이므로 실제·생성 데이터의 대표성과 추정 안정성이 중요하다. 생성 수를 늘려도 점수가 수렴하는지 반복 측정하되, 수렴 자체가 생성의 적절성을 보장하지는 않는다.

### Insight 4. FID/FVD는 절대 Threshold보다 동일 조건의 Baseline 대비 상대 평가

- **출처:** 5강 p.17–18 관련 정량 평가 학습 확장.
- **사용자가 좋다고 지정한 내용:** “같은 평가 환경에서 여러 모델의 상대적인 성능을 비교하는 용도로 사용하는 것이 일반적”이라는 설명 및 A/B/C Baseline 표.
- **개념:** FID/FVD에 모든 상황에 통용되는 `좋음/나쁨` 절대 Threshold는 없다. **평가 데이터셋, Feature Extractor, 전처리, 생성 샘플 수, 영상 길이/해상도**를 고정하고 Baseline과 개선 모델을 비교한다.
- **가상 예시:** Baseline A: FID 25 → 개선 B: 18 → 개선 C: 12. 같은 설정이라면 Feature Distribution이 실제 데이터에 더 가까워지는 경향으로 해석한다.
- **실무 적용:** 동일 평가 조건에서 모델별 차이를 측정하며, 차이가 작으면 반복 측정/편차 확인. 점수가 좋다고 Task Success나 물리적 타당성이 입증되는 것은 아니다.

## 명시적으로 지정한 미해결 개념

**없음.** 5강에서는 사용자가 별도로 “미해결로 남기자”고 지정한 개념이 없다.

---

**제외한 내용:** Trajectory Transformer vs BC, PhysWorld의 Tracking Reward, Gravity Alignment, UniPi 실행 Horizon, Real-world Transfer, 생성 영상 오류 전파 등은 학습 중 질문을 통해 이해한 강의 내용이므로, 임의로 별도의 개인 인사이트/미해결 항목에 추가하지 않았다.
