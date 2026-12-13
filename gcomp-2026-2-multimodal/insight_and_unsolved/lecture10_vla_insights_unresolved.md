# 10강 — 개인 Insights / Unresolved Questions

**근거:** 10강 학습 대화 + `멀티모달및비디오 10 vla.pdf` + `1116_vla.txt`.

원칙: **학습 중 직접 도출·지정한 인사이트**와 **추가 검증이 필요한 질문**만 기록. 강의 내용의 일반 요약은 Recap 문서에 둔다.

## Insights

### I-1. 별도 모델 여부는 Attention 정보 교환 유무만으로 결정되지 않는다 [p.14–15, p.19]

**학습 중 직접 확인한 관찰:** "Q, K, V를 만드는 Weight가 달라도 다른 DiT라고 말할 수 있겠네." 개인 인사이트로 남기도록 직접 요청함.

- Video/Action 또는 VLM/Action의 Token이 **매 Layer에서 Attention 정보를 교환하더라도**, 각 분기의 Q/K/V Projection·FFN이 독립 Parameter라면 서로 다른 모듈로 구성할 수 있다.
- `공동 Attention 계산`과 `Parameter Sharing`은 **독립적인 설계 차원**이다.
- Q를 함께 처리하는 것은 각 모달리티의 Query를 **동일 의미의 Query로 합치거나 1:1 정렬한다는 뜻이 아니다**.
- π₀에서 Action Q가 VLM K/V를 참조한다는 해석은 처음부터 맞았다. VLM Q는 **VLM 자신의 Feature 갱신**에 필요하다.
- **범위 제한:** WAM p.19의 Video DiT와 Action DiT가 π₀와 **동일한 구체 구현**이라는 증거는 슬라이드에 없다. 이 인사이트는 가능한 아키텍처 원리이지 WAM 구현의 확정적 기술이 아니다.

### I-2. 보조 생성 Objective를 역방향으로 활용할 수 있다 [p.37]

**강의 마지막 연구 질문 중 개인 인사이트로 가치 있다고 직접 지정한 내용.**

- 관측된 방향: **Video Generation Co-training → Action 성능 향상**.
- 역방향 연구 가설: **Action Prediction / Dynamics 관련 Objective를 Video·World Model에 추가 → 물리적 일관성 또는 동작 표현 개선**.
- 탐색 단위는 Inference Logic 변경이 아니라 **Training Objective·공동 예측 Target**.
- 검증 대상: 동일 Video Backbone에서 `Video-only`와 `Video + Action Objective`를 비교. 생성 품질뿐 아니라 **시간적·물리적 일관성** 개선 여부를 분리 평가해야 한다.
- **위치는 가설**이다. 효과가 있다는 결론은 강의에서 증명하지 않았다.

## Unresolved / Additional Verification

### U-1. Test-time Imagination의 진정한 기여 [p.31–32, p.37]

**남은 질문:** 미래 Video를 실제로 생성하는 Joint/IDM과 생략하는 Fast-WAM의 성능 차이가 작은 이유는 무엇인가?

- 실험 사실: LIBERO Fast-WAM **97.6**, Joint **98.5**, IDM **98.0**; Video Co-training 제거 **93.5** (%).
- 교수님이 제안한 미검증 설명: 평가 작업의 단순성 / Video Backbone의 불완전성 / Joint Generation 방식의 미성숙.
- **검증 필요:** 장기 접촉·가림·복합 조작 등 더 복잡한 환경에서 동일 데이터·Backbone·학습 예산으로 Test-time Video 생성 유무를 비교.
- 논문/강의의 `Joint/IDM 우위 = 더 깊은 Video Attention 효과`라는 인과 해석도 추가 Ablation 없이는 확정 불가.

### U-2. Fast-WAM Single Forward의 세부 구현 [p.27–29]

**핵심 개념은 해소:** 현재 관측 $f_0$만을 처리하는 Video Backbone의 **Single Forward**에서 K/V를 얻는다. **미래 Video Noise를 1 Step Denoising하는 방식이 아니다.** Action DiT는 자신의 Q/K/V를 매 Denoising Step 재계산한다.

**추가 확인 가능한 구현 질문:** Video Backbone 단일 Forward의 Timestep Embedding/Position Encoding 및 Layer별 KV 생성 코드가 정확히 어떻게 구성되는가? 강의안·녹취에는 자세한 Forward Signature가 제시되지 않았다. 구현 정확도가 필요한 경우 원 논문의 Algorithm 또는 공개 코드 확인 필요.

### U-3. Image Editing Prior가 충분한 작업의 범위 [p.35–37]

**학습 중 제기한 문제의식:** 목표 이미지는 단일 상태이고, Action은 연속적인 시간 경로다. 목표 이미지만으로 경로가 결정되지 않는다.

- **해소된 구조적 설명:** Image Editing Backbone은 목표 상태/시각적 변화를 나타내는 Feature를 제공하고, Action Expert가 로봇 Action 시연 데이터로 연속 경로를 학습한다.
- **남은 경험적 질문:** 중간 경로·접촉 순서·장애물 회피가 중요한 작업에서도 Image Editing이 Video Generation과 동등하거나 우수한가?
- **검증 필요:** 같은 Action Expert/로봇 데이터/Compute Budget에서 Image vs Video Backbone을 비교하고, 단순 목표 상태 달성 Task와 경로 제약 Task를 분리 평가.

## 자료 해석에 관한 주의

- 위 Unresolved는 **기술적으로 남은 검증 문제**이지, 모두 사용자가 직접 "모르겠다"고 지정한 개인 미해결 항목이라는 뜻은 아니다. 명시적으로 남긴 개인 인사이트는 **I-1, I-2**.
- 논문의 주장, 교수님의 비판, 학습 중 도출한 해석을 같은 수준의 사실로 취급하지 않는다.
