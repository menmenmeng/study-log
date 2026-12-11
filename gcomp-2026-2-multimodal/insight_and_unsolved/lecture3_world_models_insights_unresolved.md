# Lecture 3 — World Models: 개인 인사이트 및 미해결 개념

> **기록 원칙:** 사용자가 학습 중 **직접 인사이트로 남기자고 지정했거나**, **미해결·심화 학습 항목으로 남기자고 명시한 것만** 기록한다. 중요하다는 이유만으로 강의 내용을 임의로 추가하지 않는다.
>
> 출처 페이지는 강의안 PDF의 물리적 페이지 번호다. 강의 자체의 복습은 `lecture3_world_models_remind.md` 참조.

## 1. 사용자가 명시적으로 지정한 추가 인사이트

현재 **없음**. 학습 중 이해하고 넘어간 내용은 자동으로 개인 인사이트에 포함하지 않는다.

## 2. 사용자가 명시적으로 지정한 미해결·심화 개념

### 2.1 Likelihood · Log-Likelihood · Cross Entropy의 수학적 관계

- **출처:** `world models for RL.pdf` p.12~13, MDN(Mixture Density Network).
- **출발 질문:** “Gaussian 5개를 출력하면 모두 평균을 향하지 않나? 어떻게 서로 다른 미래의 분포를 학습하지?”
- **현재까지 확인:** MDN은 각 출력을 MSE로 정답에 맞추는 대신 **혼합분포 전체의 Likelihood**를 이용해 학습한다. Gaussian 개수는 통상 미리 정한다.
- **나중에 공부할 것:** Probability와 Likelihood의 차이, Log-Likelihood를 취하는 이유, NLL과 Cross Entropy의 관계, MDN의 학습 Gradient 및 Responsibility.
- **상태:** **의도적으로 심화 학습 보류**. 강의 진행에 필요한 개념 수준만 이해하고 넘어감.

### 2.2 Physical Plausibility의 학습 기준과 검증 방법

- **출처:** `world models.pdf` p.29~33, Physical Plausibility 및 UniState/State-based Control.
- **출발 질문:** “충돌·가림·주변 객체 반응까지 일관되게 생성하게 하려면 어떻게 설계하지? 물리적으로 타당하다는 명확한 기준이 없잖아.”
- **현재까지 확인:** 특정 객체의 상태·경로를 조건으로 주고 다른 객체의 반응을 생성모델에 맡기는 접근은 가능하지만, **물리적으로 그럴듯한 영상이 실제 물리 법칙에 정확하다는 보장은 없다**.
- **나중에 공부할 것:** 물체의 힘·접촉·마찰·상태전이의 정량 기준, 모델 학습에서 제약을 부여하는 방법, 물리 시뮬레이터·실측 데이터에 대한 검증.
- **상태:** **미해결 연구 질문으로 남기기로 명시적으로 합의**.

---

**제외한 항목:** Closed-loop, Dreaming, Cheating/Nightmare, 유용한 State Representation, 예측 Latent 재사용 등은 강의 중 이해한 핵심 개념이지만 사용자가 별도 개인 인사이트·미해결 질문으로 지정하지 않았으므로 **본 문서에서 제외**했다. 이 내용은 강의 Remind 문서에만 둔다.
