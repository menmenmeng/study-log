# 9강 — Vision-Language Models (VLM)
## 장기 복습용 Remind Note

> **자료:** `멀티모달및비디오 09 vlm.pdf` (38쪽), `1109_vlm.txt` (강의 녹취), 9강을 함께 학습한 문답.
>
> **페이지 표기:** `[p.N]`은 PDF 첫 장부터 센 페이지 번호.
>
> **목적:** 강의 순서와 교수님이 강조한 수준을 유지하면서 개념, 모델의 설계 선택, 질문·답변을 함께 남긴다. 원문에 없는 모델 구현 세부사항은 단정하지 않는다.
>
> **진행 순서:** 생성 모델과 VLM의 접점 → CLIP/SigLIP → Vision–LLM 연결(Flamingo/BLIP-2/LLaVA) → Training Recipes → Video VLM → Understanding & Generation 통합 → Evaluation.

---

# 0. VLM을 왜 배우는가? [p.1–7]

## 0.1 강의의 관점 [p.2–4]

이전 강의는 **Flow Matching, Video Generation, World Models, Physical AI, Audio–Video Generation** 등 시각 정보를 **생성**하는 방법을 중심으로 진행되었다. 이번 강의는 반대 방향인 **이미지·영상 → 언어**를 처리하는 VLM을 다룬다.

VLM 자체는 이미지 이해용 기술이지만 생성 모델에서도 활용도가 높다.

| 생성 모델에서의 역할 | 기능 | 강의 연결 |
|---|---|---|
| Condition Encoder | 텍스트·이미지 Feature를 추출해 생성 모델에 제공 | Video Models에서 학습한 Cross-Attention / Token Concatenation |
| Data Engine | 학습 이미지·영상에 Caption 작성(Re-captioning) | 영상–설명 Pair 학습 데이터 구축 |
| Evaluator | 생성 결과를 질문·기준에 맞춰 평가(VLM-as-a-Judge) | FID/FVD와 별개인 과업 특화 평가 |

다음 강의에서는 **VLM + Action Head → VLA**로 연결된다.

**학습 질문:** “Condition Encoder는 CLIP/일반 Encoder의 역할이지, VLM이라고 할 수 있나?”

**결론:** 넓은 의미에서 CLIP·SigLIP은 Vision–Language 모델에 속하지만, **이미지–텍스트 표현을 정렬하는 모델**이며 LLaVA 같은 **자연어 생성형 VLM**과는 구분한다. 모든 Condition Encoder가 VLM인 것은 아니다.

## 0.2 Data Engine과 Prompt Rewriter [p.6]

생성 모델은 학습 영상에 연결된 Caption의 **표현 방식까지 학습**한다. 따라서 유저의 간단한 프롬프트와 학습 Caption의 문체·세부 정도가 다르면, Prompt Rewriter가 더 자세한 설명으로 변환하기도 한다.

예: `a cat on a sofa` → 색·조명·카메라·배경·움직임 등을 명시한 Caption.

교수님이 강조한 구별: 생성 모델에 제공하는 프롬프트는 **자연어 명령을 그대로 이해하는 것**만이 아니라 학습 때 본 Caption Distribution과의 연관성에도 영향을 받는다.

## 0.3 VLM-as-a-Judge [p.7]

이미지 + 평가 질문 + 모델 응답 등을 VLM에 입력해 평가한다. 예: 모나리자 패러디를 얼마나 정확히 설명했는가.

다만 교수님은 **평가 프롬프트의 내용, 평가 범위(5점/10점), 대상 생성 프롬프트**가 결과 신뢰도에 큰 영향을 준다고 주의했다. 숫자만 보고 VLM 평가를 무조건 믿으면 안 된다.

---

# Part I. Contrastive Representations

# 1. CLIP [p.8–10]

## 1.1 목표와 구조 [p.9]

**CLIP = Contrastive Language–Image Pre-Training.**

- **Image Encoder**: 이미지 → Image Feature.
- **Text Encoder**: 설명 문장 → Text Feature.
- 두 Feature를 **같은 임베딩 공간에서 비교**할 수 있도록 학습.
- 강의안은 웹 기반 Image–Text Pair 약 **400M**으로 사전학습한 사례를 소개.

이미지–설명 Pair를 N개 준비하면, 모든 이미지와 모든 텍스트의 **N×N Cosine Similarity Matrix**를 만든다.

```text
               Text 1  Text 2  Text 3
Image 1          +       -       -
Image 2          -       +       -
Image 3          -       -       +

+: 대응하는 Positive Pair (대각선)
-: Batch 내 다른 설명인 Negative Pair
```

**중요:** 이때 대각선의 대응 쌍에 높은 유사도를 학습한다. 이외의 쌍은 일반적으로 Negative로 취급한다(데이터에 우연히 의미가 겹칠 수 있는 점은 일반적인 한계).

## 1.2 Symmetric InfoNCE [p.9]

한 방향만 학습하지 않는다.

1. **Image → Text:** 이미지 하나를 고정하고 N개 Text 중 정답을 고르는 Softmax + Cross-Entropy.
2. **Text → Image:** 텍스트 하나를 고정하고 N개 Image 중 정답을 고르는 Softmax + Cross-Entropy.
3. 두 Loss의 평균으로 Image Encoder와 Text Encoder를 함께 업데이트.

\[
\mathcal L_{\mathrm{CLIP}}
=\frac12(\mathcal L_{I\rightarrow T}+\mathcal L_{T\rightarrow I})
\]

강의에서는 이를 **Symmetric InfoNCE**라고 소개했다. 세부 유도보다는 “대각선 정답을 가로·세로 양방향에서 맞히는 Cross-Entropy”가 핵심.

## 1.3 Zero-shot Classification [p.10]

사전학습한 Image/Text Encoder를 이용하면 **새로운 이미지 분류용 Head를 학습하지 않고도** 클래스 이름으로 이미지 분류가 가능하다.

```text
Class names: dog, cat, bird
         ↓ 템플릿
"a photo of a dog" / "a photo of a cat" / ...
         ↓ Text Encoder
각 클래스의 Text Feature

분류 대상 이미지 → Image Encoder → Image Feature
         ↓
Cosine Similarity 비교 → 가장 유사한 클래스
```

\[
\hat y=\arg\max_{c}\cos(f_I(x),f_T(\mathrm{prompt}(c)))
\]

Zero-shot은 **분류 대상 클래스에 맞춰 새 분류기를 학습하지 않는다**는 뜻이지, CLIP이 사전학습되지 않았다는 뜻은 아니다.

---

# 2. SigLIP [p.11]

**SigLIP = Sigmoid Loss for Language–Image Pre-Training.** CLIP과 목표는 같다: 올바른 Image–Text Pair는 가까워지고, 잘못 연결된 Pair는 멀어지게 학습한다.

| | CLIP | SigLIP |
|---|---|---|
| 목적 | 이미지–텍스트 정렬 | 이미지–텍스트 정렬 |
| 학습 단위 | 한 이미지와 여러 텍스트의 **상대적 비교** | Image–Text Pair **각각의 일치 여부** |
| Loss | Softmax Cross-Entropy | Pairwise Sigmoid Loss |
| 정답/오답 | Softmax의 상대적 경쟁 | 각 Pair에 Positive/Negative 레이블 |

**학습 질문:** “어차피 동일한 목표인데 무엇이 다른가?”

- CLIP은 **다른 후보의 점수**가 바뀌면 동일한 정답 Pair에 대한 Softmax 확률/개별 Loss도 바뀐다.
- SigLIP은 각 Pair에 대한 Binary Logistic Loss를 **개별 계산**한 뒤 합친다. 다른 Pair 점수가 바뀌어도 **해당 Pair의 개별 Loss 수식 값은 직접 바뀌지 않는다**.
- 다만 최종 학습에서는 모든 Pair의 Loss가 합산되므로, 서로 다른 Pair의 Gradient가 **공유 Encoder 파라미터에 함께** 작용한다.

교수님은 SigLIP이 여러 Downstream Task에서 좋은 성능을 보여 근래 VLM의 Vision Encoder로 자주 쓰인다고 설명했다.

**명시적 미해결 개념 [p.11]:** 사용자는 “Softmax를 Pairwise Sigmoid로 바꾸면 **왜 학습이 유리해지고 실제 성능이 개선되는지 직관적 메커니즘을 모르겠다**”고 밝히고 **추후 학습**하기로 지정했다. ‘Sigmoid가 본질적으로 항상 우수하다’는 결론은 아니다.

---

# 3. CLIP/SigLIP의 한계 [p.12]

강의안이 강조하는 한계는 **하나의 이미지당 하나의 Global Vector를 이용한 전체 의미 유사도 비교**다.

- **Counting:** 물체 개수 세기.
- **Spatial Relations:** 왼쪽·오른쪽 등 위치 관계.
- **Fine-grained Grounding:** 특정 물체가 이미지의 어느 부분에 존재하는지.
- **Text Encoder의 Bag-of-words 경향:** 단어가 비슷하지만 역할·순서가 달라진 문장을 잘 구별하지 못할 수 있음.

예: `a dog chasing a cat`과 `a cat chasing a dog`는 단어는 거의 같지만 관계는 정반대.

강의의 전환점: **Image–Text Global Similarity를 넘어, LLM이 복수의 Visual Token을 읽는 생성형 VLM이 필요**하다.

**학습 질문:** “CLIP Vision Encoder를 VLM에 재사용하면 똑같은 단점을 그대로 가져오지 않나?”

- VLM은 CLIP을 사용할 때 **단일 Global Embedding만 사용할 필요가 없다**.
- 예를 들어 LLaVA는 CLIP ViT의 **전체 문맥이 반영된 여러 Patch Features**를 LLM에 전달한다.
- 그 Patch들은 따로 잘라낸 단독 이미지들을 CLIP에 새로 입력하는 것이 아니라, **원본 전체 이미지가 ViT의 Patchify + Self-Attention을 거쳐 만들어낸 토큰**이다.
- 그럼에도 Global Contrastive Objective에서 학습한 시각 표현이 세부 개수·위치 관계를 완전히 보존한다고 보장되지는 않는다.

---

# Part II. Connecting Vision to LLMs

# 4. 공통 아키텍처 [p.13–14]

대부분의 생성형 VLM을 다음 형식으로 이해할 수 있다.

```text
Image → Vision Encoder → Visual Features
                              ↓
                          Connector
                              ↓
                      LLM이 읽는 표현
                              +
                        Text Question
                              ↓
                             LLM
                              ↓
                        Language Answer
```

Connector는 단순히 숫자의 차원을 맞추는 것뿐 아니라, **서로 다른 방식으로 사전학습된 Vision Encoder와 LLM의 표현을 연결**한다.

교수님이 제시한 세 가지 설계 선택:

1. **Visual Token을 몇 개로 만들 것인가?**
2. **LLM의 어디로 연결할 것인가?** Input Concat / 내부 Cross-Attention 등.
3. **무엇을 Freeze하고 무엇을 학습할 것인가?**

---

# 5. Flamingo [p.15]

## 5.1 핵심 구성

```text
이미지/영상 프레임
     ↓
Frozen Vision Encoder (NFNet)
     ↓ 가변 길이 Visual Features
Perceiver Resampler (64 learned queries)
     ↓ 고정 개수 Visual Tokens (64개)
LLM 내부에 추가된 Gated Cross-Attention
     ↓
Frozen LLM 기반 Text Generation
```

**Perceiver Resampler:** 입력 Feature의 수가 이미지 크기·프레임 수 등에 따라 바뀌어도, **Learned Query 64개**가 Visual Features에 Cross-Attention해서 **출력 64개**를 만든다.

- Q: 64개의 Learned Query에 기반한 표현.
- K, V: Vision Encoder Visual Features를 Resampler 내부의 Projection으로 변환한 표현.

\[
Q=Z_qW_Q,\quad K=Z_vW_K,\quad V=Z_vW_V
\]

## 5.2 질문: K/V의 W는 어떻게 학습하나? Feature 수가 가변적이지 않나?

**결론:** *Visual Feature의 개수*와 *각 Feature의 차원*은 다르다.

\[
Z_v\in\mathbb R^{N\times d_v},\quad W_K\in\mathbb R^{d_v\times d_k}
\]

- **N은 가변**이어도 각 Feature Dimension \(d_v\)는 고정.
- 동일한 \(W_K, W_V\)를 모든 Feature에 공유 적용 가능.
- Query가 64개이므로 Cross-Attention의 **출력 길이도 64개**다.
- NFNet은 Frozen이지만 Resampler의 Learned Queries와 Projection Weight는 학습 가능.

이는 사용자가 질문한 뒤 바로 납득했던 포인트.

## 5.3 Flamingo의 LLM 연결

일반적인 Input Concat이 아니라 **LLM 블록 사이에 Gated Cross-Attention을 새로 추가**한다. 기존 LLM Weight는 Frozen이며 추가 모듈이 학습된다. 교수님은 Gating의 세부 수식은 강의에서 다루지 않았다.

---

# 6. BLIP-2와 Q-Former [p.16]

## 6.1 아키텍처

```text
Frozen Image Encoder
     ↓ Visual Features
Q-Former (32 Learned Queries)
     ↓ 32개 출력 표현
Projection → LLM 입력 Soft Prompt
     ↓
Frozen LLM
```

Flamingo와 마찬가지로 Learned Query로 Visual Feature를 선택·압축하지만, **LLM 내부에 별도 Cross-Attention 모듈을 추가하지 않고 입력 Soft Prompt로 연결**한다.

## 6.2 Stage 1: Vision–Language Representation Learning

LLM을 직접 학습시키기 전, **Q-Former가 Visual Feature에서 언어와 관련된 정보를 추출하도록** 학습한다.

| Objective | 정확한 확장 | 교수님 설명의 요지 |
|---|---|---|
| ITC | Image–Text Contrastive | 대응되는 이미지와 텍스트의 Representation 정렬 |
| ITM | Image–Text Matching | 이미지·텍스트가 실제 일치하는 Pair인지 판별 |
| ITG | Image-grounded Text Generation | 이미지 정보를 이용해 텍스트/Caption 생성 |

교수님은 용어와 역할을 설명했지만 **개별 Loss의 세부 계산식과 Mask 구현**까지 유도하지 않았다.

**학습 질문:** “이건 Vision Encoder나 CLIP을 다시 학습하는 것 같지 않나?”

- 역할이 유사한 부분이 있다. 특히 **ITC는 CLIP 계열과 같은 Image–Text 정렬 Objective**다.
- 다만 Q-Former는 **이미 사전학습된 Frozen Vision Encoder의 출력**을 입력받아 언어적으로 유용한 정보를 **32개 Query 기반 표현으로 압축·변환**한다.
- CLIP의 이미지 전체 글로벌 유사도 학습과 완전히 같은 모델 구조는 아니다.

## 6.3 Stage 2: Vision-to-Language Generative Learning

Stage 1의 표현을 **Frozen LLM이 실제로 읽을 수 있도록** Projection과 Q-Former 연결부를 학습한다. 언어 생성 Loss를 이용해 LLM의 입력으로 쓰일 **Soft Prompt**를 구성한다.

교수님이 강조한 차이: Flamingo는 LLM 내부에 새 모듈이 끼어들어가지만, **BLIP-2는 LLM 구조와 Weight를 유지**한다.

---

# 7. LLaVA: Visual Instruction Tuning [p.17]

## 7.1 단순한 Connector

```text
CLIP ViT-L/14의 여러 Contextualized Patch Features
                  ↓
      Linear Projector / MLP Projector
                  ↓
              LLM Input
                  ↓
           LLM (Vicuna)
```

- 원래 LLaVA: **Linear Projection**.
- LLaVA-1.5: **2-layer MLP Projector**.
- Flamingo/BLIP-2와 달리 Learned Query 기반 Resampler/Q-Former를 연결부로 사용하지 않는다.
- 대신 여러 Visual Patch Features를 직접 LLM 입력에 전달한다.

## 7.2 두 단계 학습

| 단계 | Vision Encoder | Projector | LLM |
|---|---|---|---|
| Stage 1: Feature Alignment | Frozen | Train | Frozen |
| Stage 2: Visual Instruction Tuning | Frozen | Train | **Train** |

강의안 p.17은 GPT-4로 **Caption 및 Bounding Box 정보**를 바탕으로 만든 **158K Instruction Samples**를 소개한다. *교수님의 강의 녹취에는 별도 숫자를 구두로 다르게 언급하는 대목이 있지만, 노트에서는 슬라이드 기재인 158K를 기준으로 표기한다.*

**학습 질문:** “LLaVA는 Connector를 최소화한 것이 핵심인가?”

**결론:** 단순 Connector가 중요하지만 **LLM까지 Stage 2에서 Fine-tuning**한다는 것도 큰 차이. ‘Connector 최소화 + LLM의 시각 정보 적응’이 함께 나타나는 선택.

---

# 8. Resolution vs Token Count [p.18–20]

이 구간은 학습 중 가장 많이 혼동했던 부분이므로 **기본 LLaVA-1.5 / Multi-Crop 개념도 / Qwen2-VL**을 분리한다.

## 8.1 기본 LLaVA-1.5 [p.20 표]

- 강의안의 기본 비교 설정은 **336px 입력 → 이미지당 576 Visual Tokens**.
- 이미지를 해당 입력 해상도로 Resize하는 기본 설정에서는 **원래 이미지 해상도가 달라져도 토큰 수가 576개**.
- 고해상도를 무조건 축소하면 **작은 물체·글자 정보가 손실**될 수 있다.

## 8.2 p.18의 Multi-Resolution / Crop 그림

그림은 다음 *확장 아이디어*를 설명한다.

```text
원본 이미지 ──> 여러 Crop을 각각 Encode ─┐
          └─> 전체를 Resize 후 Encode ──┤
                                       └─> Visual Tokens 이어붙이기 → LLM
```

- Crop Token: 세부 내용.
- 전체 축소 이미지 Token: 전체 문맥.
- **이 둘을 각각의 Token으로 Sequence에 구성하여** LLM이 Attention으로 활용.
- Crop 수가 늘면 **전체 Visual Token 수도 증가**해 계산 비용이 커질 수 있다.

**주의:** p.18의 Multi-Resolution **개념도와 p.20의 기본 LLaVA-1.5 576 Token 설정을 동일한 실행 설정이라고 혼합하지 않는다.** 특정 버전·확장 구현의 구체적 처리 방식은 강의안만으로 일반화하지 않는다.

**학습 질문 1:** “Global Tokens 다음에 Crop Tokens가 오면 순서가 어긋나지 않나?”

- 여기서 다루는 것은 영상 프레임 간 **시간 순서가 아니라, 하나의 이미지에서 얻은 공간/해상도 표현**이다.
- 실제 모델은 Crop 순서, 위치 표현 등으로 **어느 영역에 해당하는 Token인지 학습 가능**해야 한다. 단순 이어붙이기만으로 공간 관계 인식이 보장되지는 않는다.

**학습 질문 2:** “기본 모델에서 토큰 수가 고정인데 왜 Token 증가 비용을 말했나?”

- **기본 고정 입력:** 이미지당 연산량은 대략 고정. 대신 세부 정보 손실.
- **여러 Crop의 추가 처리:** Crop Token이 늘어나 연산량 증가.
- 이전 설명에서 두 경우를 혼합해 혼란을 만들었으며, 이 노트에서는 구분한다.

## 8.3 Qwen2-VL의 Dynamic Resolution [p.19–20]

- 이미지를 **동적인 해상도/패치 수**에 맞춰 처리.
- 시각 Token 개수가 입력 이미지에 따라 가변.
- 강의안 p.20: **MLP + 2×2 Merge**, Dynamic Visual Tokens, LLM Fine-tuning.
- Crop 개수를 가변화하는 방식과 동일한 의미는 아니며, **입력별 가변 길이의 시각 표현 자체를 모델이 지원하는 접근**으로 이해한다.

**4모델 비교 — p.20 원표**

| Model | Connector | Visual Tokens / Image | LLM |
|---|---|---|---|
| Flamingo | Perceiver Resampler + Gated Cross-Attention | 64 | Frozen |
| BLIP-2 | Q-Former | 32 | Frozen |
| LLaVA-1.5 | MLP Projector | 576 (336px) | Fine-tuned |
| Qwen2-VL | MLP + 2×2 Merge | Dynamic | Fine-tuned |

**교수님의 핵심:** 세부 시각 정보를 더 보존하려면 Token 비용을 치러야 할 수 있으므로 **해상도·정확도·연산량을 함께 고려**해야 한다.

---

# Part III. Training Recipes

# 9. VLM의 3단계 학습 [p.21–22]

| Stage | 목표 | 대표 데이터·Loss 성격 |
|---|---|---|
| 1. Alignment Pre-training | Visual Feature를 LLM 입력 공간에 연결 | Image–Caption Pairs, Connector 학습 |
| 2. Instruction Tuning (SFT) | 이미지/문서/영상 질문에 답하기 | VQA, OCR, Chart, Document, Conversation |
| 3. Preference Learning | 응답 선호도·사실성 개선 | RLHF / DPO |

왜 Alignment가 먼저인가? 사전학습된 **큰 Vision Encoder와 LLM을 Freeze하고 작은 Connector를 먼저 맞추면**, 모든 큰 Weight를 초반부터 변경하는 방식보다 안정적인 출발점을 갖기 쉽다. 교수님도 Connector를 맞추지 않은 채 전체를 학습하면 불안정할 수 있다고 강조했다.

## 9.1 데이터 종류 [p.23]

- **LAION, CC (Conceptual Captions):** Image–Caption Pair.
- **MMC4, OBELICS:** 문서 안에서 여러 Text/Image가 섞인 **Interleaved Data**.
- **OCR/Chart/Document 데이터:** 글자·문서·표 등 세부 시각 과업.
- **Strong LLM 기반 Synthetic Instruction:** 기존 문서/Caption에서 질문–답변 생성.

**구분:** Image–Caption Pair는 개별 이미지 설명의 짝. Interleaved Document는 이미지와 문장이 혼합된 **다중 맥락**까지 다룬다.

교수님은 Synthetic Instruction이 잘못 생성되면 모델이 오답을 학습할 수 있다는 문제를 Hallucination 주제로 연결했다.

## 9.2 Hallucination과 선호도 학습 [p.24]

VLM이 **이미지에 존재하지 않는 물체를 있다고 말하는 현상** 등.

강의 녹취의 예시는 질문이 이미지에 없는 물체의 존재를 전제할 때, 모델이 그 전제를 받아들여 색상 등을 지어내는 상황이다. 이는 **Object Hallucination**의 사례이며 뒤쪽 p.36의 **Text-only Shortcuts**와 같은 개념이라고 단정하지 않는다.

교수님이 소개한 완화 기법:

- **LLaVA-RLHF:** 사실성을 반영한 Reward Model.
- **RLAIF-V:** 사람 대신 AI(예: Open-source Model)의 피드백 사용.
- **DPO:** 사실에 충실한 응답을 Hallucination 응답보다 선호하도록 학습.

중요: **Preference Learning도 사실성 문제를 완전히 해결하지는 않는다**. 사람의 선호가 항상 사실성에 일치하지 않을 수 있으므로 데이터와 평가가 중요하다.

## 9.3 단계별 Freeze 전략 [p.25]

| Stage | Vision Encoder | Connector | LLM |
|---|---|---|---|
| 1. Alignment | Frozen | Train | Frozen |
| 2. Instruction Tuning | Frozen or tuned | Train | Train |
| 3. Preference | Frozen | Frozen or train | Train |

*대표적 Recipes 표이며 모든 VLM에 동일하게 적용되는 규칙은 아니다.*

---

# Part IV. Video VLMs

# 10. Video VLM이 어려운 이유 [p.26–27]

Video에는 프레임 수만큼 Visual Token이 늘어난다.

\[
576\;\mathrm{tokens/frame}\times64\;\mathrm{frames}
=36,864\;\mathrm{tokens}
\]

추가 문제:

- **Redundancy:** 인접 프레임의 배경·물체·장면이 거의 같아 불필요한 중복.
- **Temporal Order:** 사건 발생 순서가 의미를 결정하며, 이미지처럼 정적인 위치 정보만으로는 부족.
- **Attention 비용:** LLM에 모든 프레임의 모든 Patch Token을 넣으면 연산·메모리 사용량 증가.

해결에는 **어떤 프레임을 볼지**, **한 프레임을 몇 Token으로 표현할지**, **시간을 어떻게 표현할지**가 필요하다.

# 11. Frame Sampling [p.28]

| 방식 | 원리 | 주의점 |
|---|---|---|
| Uniform Sampling | 고정 간격으로 일부 프레임 선택(강의안 예: 8–32 frames) | 사이에 발생한 사건 누락 가능 |
| Keyframe Selection | 변화량·Similarity 또는 질문 관련성으로 프레임 선택 | 중요한 사건을 잘 선택해야 함 |
| Dynamic FPS (Qwen2.5-VL) | 여러 시간 해상도/프레임 레이트에 대응 | 실제 FPS 결정 알고리즘은 강의에서 상세 설명하지 않음 |

교수님은 **인접 프레임은 대체로 비슷하고, 갑자기 많이 바뀌면 중요 프레임일 수 있다**고 설명. VLM에서는 질문과 관련된 구간 선택도 중요한 접근이다.

# 12. Temporal Token Compression [p.29]

**프레임 자체를 제거**하는 대신, Visual Feature를 만든 뒤 그 Token의 수를 줄이는 방법.

- **Spatial Pooling per Frame:** 프레임별 공간 축의 Feature를 압축.
- **LLaMA-VID:** 프레임당 2개 Token (**Context Token + Content Token**).
- **Token Merging:** 시간·공간적으로 유사한 Token들을 병합. 예: 반복되는 바다 배경.

교수님은 Token Compression이 Video VLM 외에도 **모델 경량화**에서 활용될 수 있다고 설명했다.

# 13. Temporal Position Encoding (M-RoPE) [p.30]

1차원 Sequence 순서만 붙이면 Video의 **시간 t / 세로 h / 가로 w** 위치를 제대로 구분하기 어렵다.

- **M-RoPE:** Multimodal Rotary Position Embedding. 시간·높이·너비 축의 Position ID를 구분하여 위치 정보를 반영.
- **Qwen2.5-VL:** Temporal ID를 **절대 영상 시간**에 대응하도록 조절해 “몇 초에 사건 발생” 같은 *second-level event localization*을 지원.
- 8강의 Audio–Motion Aligned RoPE와 연결되는 개념: **서로 다른 토큰화 방법에서도 실제 시간과 모델 위치 정보를 일치**시키는 것.

교수님은 각 RoPE 변형의 수학적 세부 구현을 모두 설명하기보다 **축과 시간 대응을 이해**하도록 강조했다.

# 14. Long Video Understanding [p.31]

수십 분·1시간 분량의 모든 프레임을 하나의 Context Window에 넣기 어려움.

```text
긴 Video → Streaming Encoder → 구간별 특징 / Memory Bank
                                        ↓
                                    Query 관련 Clip 검색
                                        ↓
                                   VLM/LLM에서 답변
```

- Memory Bank와 Streaming Encoder를 통해 **오래된 구간을 압축·보존**.
- 질문에 맞는 구간을 검색한 뒤 LLM에 제공하는 방식은 RAG와 구조적으로 유사할 수 있음.
- 남는 문제: **Temporal Reasoning, Causality, Event Counting**. 관련 Clip을 검색해도 중요한 사건이 빠지면 정확히 세기 어려울 수 있다.

---

# Part V. Unified Understanding & Generation

# 15. 통합 모델이 필요한 이유 [p.32]

기존 생성형 VLM은 주로 **Image/Video → Language**였다. 다음 모델들은 이미지 **이해와 생성**을 하나의 모델 안에서 다룬다.

# 16. Chameleon: Early Fusion [p.33]

- 이미지를 **VQ Tokenizer**로 이산적인 Image Token ID로 변환.
- Text Token과 Image Token을 **하나의 Mixed Sequence**에 놓음.
- **하나의 Autoregressive Transformer**에서 순차적인 Next-token Prediction.

```text
Text Tokens + VQ Image Tokens
             ↓
      Mixed Modal Sequence
             ↓
    Autoregressive Transformer
             ↓
       Text 또는 Image Tokens
```

장점은 한 가지 AR 모델링 틀로 이해·생성을 통합한다는 것.

강의안의 단점:

- VQ로 연속 시각 정보를 이산화할 때 **세부 정보 손실** 가능.
- 규모가 커질 때 **Training Instability**.

교수님은 학습 안정화 기법의 세부 방법까지는 다루지 않았다.

# 17. Transfusion [p.34]

**Transformer 하나, 서로 다른 두 생성 목표와 Attention 정책.**

| Modal | 생성 Objective | Attention |
|---|---|---|
| Text | AR Next-token Prediction / CE Loss | Causal Attention |
| Image | 연속 Latent Diffusion Denoising | 동일 이미지 내부 Bidirectional Attention |

\[
\mathcal L=\mathcal L_{\mathrm{text}}+\lambda\mathcal L_{\mathrm{image}}
\]

- Text는 미래 Token을 보면 안 됨.
- Image는 하나의 이미지 속 여러 부분을 **같은 Denoising 단계에서 함께** 다루므로 이미지 내부의 서로 다른 영역을 참조할 수 있음.
- 교수님은 이미지 쪽에 Diffusion 대신 **Flow Matching 계열도 고려 가능**하다고 설명.

**Chameleon vs Transfusion:** 모든 모달리티를 VQ/AR로 통일하느냐, **Transformer를 공유하면서 모달리티별 생성 방법과 Loss는 구분**하느냐.

# 18. Janus와 BAGEL [p.35]

강의 끝 무렵이어서 교수님이 상세 구현을 생략하고 아키텍처 중심으로 간단히 소개했다.

**Janus**

- **Understanding Encoder = SigLIP** 계열.
- **Generation 쪽 = VQ Tokenizer** 계열.
- 입력 표현을 두 작업에 맞춰 **분리(Decoupled Encoders)**하면서 Transformer는 공유.

**BAGEL**

- **Mixture-of-Transformers**: Understanding과 Generation 담당 Expert를 구분.
- Multimodal Self-Attention을 통해 정보 교환.
- Interleaved Web 및 Video 데이터를 활용.
- 편집·World Navigation 같은 능력을 언급했지만, 교수님은 특히 **World Navigation의 구체적 작동을 충분히 검토하지 않아 상세 설명을 피했다**.

| 모델 | 통합 설계의 핵심 |
|---|---|
| Chameleon | Text+Image 모두 VQ/이산 Token 기반 AR |
| Transfusion | 하나의 Transformer + Text AR / Image Diffusion |
| Janus | Understanding vs Generation **입력 Encoder를 분리** |
| BAGEL | Understanding vs Generation **Transformer Expert를 분리** |

---

# Part VI. Evaluation / 마무리

# 19. 평가 벤치마크 [p.36]

| Benchmark | 평가 목적 |
|---|---|
| MMMU | 대학 수준 지식이 필요한 Multimodal Reasoning |
| Video-MME | 영상 내용과 시간적 이해 |
| POPE | 이미지에 **없는 물체를 있다고 답하는 Object Hallucination** 검증 |

## 19.1 점수 해석의 세 가지 주의점

1. **Benchmark Contamination:** 평가 데이터가 학습에 섞이면 성능이 부풀려질 수 있다.
2. **LLM-as-a-Judge Bias:** 평가 모델 자체의 선호·편향과 Prompt 설계의 영향.
3. **Text-only Shortcuts:** 이미지를 보지 않아도 문제 텍스트의 단서로 정답을 추측할 수 있는 평가 문제.

**학습 질문:** “교수님이 Text-only Shortcuts 예시를 들었던 것 같은데?”

**확인 결과:** 녹취에서 실제로 찾은 구체적인 예시는 **이미지에 없는 개의 색깔을 답하게 되는 식의 Object Hallucination**에 관한 것. **Text-only Shortcuts 자체의 별도 구체적 예시라고 확인되지는 않았다.** 두 개념을 혼동하지 않는다.

# 20. 교수님의 최종 요약 [p.37–38]

강의안의 네 가지 핵심을 그대로 압축하면:

1. **CLIP/SigLIP:** Shared Image–Text Embedding Space.
2. **Connector + LLM:** Vision을 여러 Visual Tokens로 LLM에 전달.
3. **Video VLM:** Token Budget과 시간적 구조 처리의 어려움.
4. **Unified Models:** 이해와 생성을 하나의 모델에 통합.

다음 **10강 Vision–Language–Action**: *VLM + Action Head*.

---

# Remind Checklist

- [ ] CLIP의 N×N Similarity Matrix와 양방향 InfoNCE를 설명할 수 있다.
- [ ] CLIP의 Zero-shot Classification 방법을 설명할 수 있다.
- [ ] SigLIP의 Pairwise Sigmoid가 CLIP의 Softmax와 **구조적으로** 어떻게 다른지 안다. **성능 개선 메커니즘은 미해결로 별도 기록.**
- [ ] Global CLIP Embedding과 ViT의 Contextualized Patch Features를 구분한다.
- [ ] VLM의 공통 구조 **Vision Encoder → Connector → LLM**을 이해한다.
- [ ] Flamingo의 **64 Learned Queries**, BLIP-2의 **32 Q-Former Queries**, LLaVA의 **MLP Projector**를 구분한다.
- [ ] BLIP-2의 **ITC/ITM/ITG → LLM 연결** 두 단계 목적을 구분한다.
- [ ] LLaVA의 **기본 576 Tokens**와 **Multi-Crop 확장**의 비용을 혼동하지 않는다.
- [ ] Alignment → SFT → Preference Learning의 Freeze 전략을 설명한다.
- [ ] Video VLM의 Frame Sampling / Token Compression / M-RoPE / Memory Bank를 구분한다.
- [ ] Chameleon·Transfusion·Janus·BAGEL의 통합 전략 차이를 안다.
- [ ] VLM 평가에서 Hallucination / Contamination / Judge Bias / Text-only Shortcut을 구분한다.

**9강 학습 완료: PDF p.1–38.**
