# k8s-infra

Kubernetes(CKA, LFS258)와 관련 CS 지식 정리.

```
k8s-infra/
├── study_plan.md      강의 구성, 주차별 일정, 진도
├── chapters/          강의 장별 정리 (chNN_주제.md)
├── concepts/          주제별 개념 정리 (여러 장에서 참조)
└── materials/         강의 PDF (git 제외)
```

| 문서 | 내용 |
|---|---|
| [study_plan.md](study_plan.md) | 강의 구성, 주차별 일정, 진도 |
| [chapters/ch03_installation.md](chapters/ch03_installation.md) | 3장: 계층 구조, 구성 요소, 설치 흐름, 명령어 |
| [concepts/networking.md](concepts/networking.md) | Kubernetes 네트워크: IP 종류, kube-proxy, namespace, Service type |
| [concepts/security.md](concepts/security.md) | 키, 서명, 인증서, TLS, token, kubeadm join 흐름 |
| [concepts/cs_basics.md](concepts/cs_basics.md) | 일반 CS 용어: OS, 셸, 컨테이너, 네트워크, 데이터 형식, 보안 |

규칙:
- 장 정리는 `chapters/chNN_주제.md` (두 자리 번호). 요약과 링크만 둔다.
- 장 정리에서 강의 밖 내용은 `(보강)`으로 표시한다.
- 개념 상세는 `concepts/`에 한 번만 쓴다. 새 주제는 `concepts/주제.md`.
- 접두사(`k8s_`)나 꼬리말(`_recap`, `_deep_dive`)은 붙이지 않는다.
