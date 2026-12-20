# 3장 Installation and Configuration 정리

LFS258 3장, Lab 3.1–3.5 (2026-12-20 완료). Ubuntu 24.04, Kubernetes 1.34.2, containerd, Cilium 1.19.1.
네트워크 상세는 [networking.md](../concepts/networking.md), join의 인증서/token 상세는 [security.md](../concepts/security.md).

표시 규칙: 표시 없음 = 강의 본문, Lab 내용. **(보강)** = 강의 밖에서 질문하며 보탠 내용. 명령어 옆 설명 주석과 표 구성 방식은 대부분 보강.

## 0. 3장에서 한 일

| Lab | 내용 |
|---|---|
| 3.1 | cp 노드 준비 → containerd, kubeadm 설치 → `kubeadm init` → Cilium 설치 |
| 3.2 | worker 노드 준비 → `kubeadm join` |
| 3.3 | cp taint 제거, 시스템 Pod 확인, crictl 설정 |
| 3.4 | nginx Deployment 생성, YAML 다루기, Service(ClusterIP), scale |
| 3.5 | Pod 환경 변수, LoadBalancer/NodePort로 외부 접속 |

## 1. 계층 구조

### 1.1 클러스터 → 노드 → Pod → 컨테이너

```
Cluster
├── Node: cp (control plane)
│   └── Pod ── Container
└── Node: worker
    └── Pod ── Container
```

- 노드 = VM 또는 서버 한 대. 커널 하나. (보강)
- Pod = 배포 최소 단위. 컨테이너 1개 이상이 IP, 스토리지, namespace를 공유.
- 컨테이너 = 노드 커널을 공유하는 격리된 프로세스. (보강)

### 1.2 노드 하나의 소프트웨어 층 (보강: 그림 구성)

```
Linux 커널 (namespace, cgroup, iptables)
└── systemd
    ├── containerd ── 컨테이너 실행 (crictl로 조회)
    └── kubelet ──── containerd에 Pod 실행 지시
         ├── static pod (cp만): kube-apiserver, etcd, kube-scheduler, kube-controller-manager
         ├── DaemonSet Pod (모든 노드): kube-proxy, cilium
         └── 일반 Pod: coredns, 앱 (nginx 등)
```

- kubelet은 Pod가 아니라 systemd가 관리하는 시스템 프로세스. 컨테이너를 띄우는 주체라서 컨테이너 안에 있을 수 없다. (이유는 보강)
- static pod: kubelet이 `/etc/kubernetes/manifests/*.yaml`을 보고 직접 띄운다. API server 없이도 뜬다. (보강)

### 1.3 구성 요소

역할은 강의, 실행 방식과 고장 시 증상 열은 보강.

| 구성 요소 | 역할 | 실행 방식 | 고장 시 증상 |
|---|---|---|---|
| kube-apiserver | 모든 요청의 창구. etcd와 대화하는 유일한 컴포넌트 | static pod | kubectl 자체가 안 됨 |
| etcd | 클러스터 상태 저장 (key-value) | static pod | API server도 이상해짐 |
| kube-scheduler | Pod를 둘 노드 결정 | static pod | 새 Pod가 Pending (노드 미배정) |
| kube-controller-manager | watch-loop 컨트롤러 모음 (ReplicaSet, Endpoint, CSR 서명 등) | static pod | Pod가 안 생기거나 복구 안 됨 |
| kubelet | 노드에서 Pod 실행, 상태 보고 | systemd | 노드 NotReady |
| containerd | 컨테이너 실행 | systemd | ContainerCreating에서 멈춤 |
| kube-proxy | Service IP → Pod IP 규칙 | DaemonSet | Service 접속 불가 |
| CoreDNS | 이름 → Service IP | Deployment | 이름으로는 안 되고 IP로는 됨 |
| Cilium (CNI) | Pod IP 부여, Pod 간 통신 | DaemonSet | 노드 NotReady, Pod 간 통신 불가 |

통신 규칙: 모든 컴포넌트는 API server하고만 대화한다. etcd에는 API server만 접근한다. (보강)

```
kubectl ─┐
scheduler ─┼──▶ kube-apiserver ──▶ etcd
controller-manager ─┤
kubelet, kube-proxy ─┘
```

### 1.4 워크로드 객체

```
Deployment          롤링 업데이트, 롤백 담당
└── ReplicaSet      Pod 개수 유지
    └── Pod         (podSpec으로 생성)
        └── Container (image)

Service ──(label selector: app=nginx)──▶ Endpoints/EndpointSlice ──▶ Pod IP:port 목록
```

- label이 객체들을 엮는다. Deployment, ReplicaSet, Service 모두 selector로 Pod를 찾는다.
- spec은 kubectl/API server가 만들고, image는 레지스트리(Docker Hub 등)에서 온다. 둘은 별개. (보강)

Pod 이름으로 만든 주체 구분 (보강):

| 패턴 | 예 | 만든 주체 |
|---|---|---|
| `이름-노드명` | `etcd-cp` | static pod |
| `이름-해시-랜덤` | `coredns-66bc5c9577-ljdbf` | Deployment → ReplicaSet |
| `이름-랜덤` | `kube-proxy-sfvj2` | DaemonSet |

### 1.5 Service type

Lab에서 ClusterIP, LoadBalancer(`<pending>`), NodePort 접속을 해 봤다. 세 type의 포함 관계 정리는 보강.

```
LoadBalancer   외부 LB의 External IP   (클라우드 컨트롤러 필요. 없으면 <pending>)
└── NodePort   모든 노드 IP의 30000–32767 포트
    └── ClusterIP   클러스터 내부 가상 IP (기본값)
```

`PORT(S) 80:32753/TCP` = ClusterIP 포트 80, NodePort 32753. 동작 원리는 [네트워크 노트](../concepts/networking.md#5-service-type과-외부-접근).

### 1.6 배치 제어: taint와 toleration

| | 붙는 곳 | 뜻 |
|---|---|---|
| taint | 노드 | 출입 제한 (`key=value:effect`) |
| toleration | Pod | 그 제한을 견딤 (허가일 뿐, 그 노드로 가라는 지시는 아님) |
| nodeSelector, affinity | Pod | 특정 노드로 끌어당김 (보강) |

effect: `NoSchedule`(새 Pod 금지), `PreferNoSchedule`(되도록 피함), `NoExecute`(기존 Pod도 쫓아냄). (보강)
kubeadm은 cp에 `node-role.kubernetes.io/control-plane:NoSchedule`을 건다. DaemonSet은 toleration이 있어서 cp에도 뜬다. (DaemonSet 부분 보강)

### 1.7 접속 설정 파일 (보강: 표 구성)

| 도구 | 대상 | 설정 파일 |
|---|---|---|
| kubectl | API server | `~/.kube/config` (cp의 `/etc/kubernetes/admin.conf` 복사) |
| crictl | containerd | `/etc/crictl.yaml` |
| kubelet | API server | `/etc/kubernetes/kubelet.conf` (보강) |

- worker에는 kubeconfig가 없어서 kubectl이 `localhost:8080` 에러를 낸다.
- kubeconfig context: 어느 클러스터, 어느 namespace에 명령할지. 시험은 문제마다 `kubectl config use-context`. (보강)

## 2. 설치 흐름

| 단계 | cp | worker | 하는 일 |
|---|---|---|---|
| swap 끄기, 커널 모듈, sysctl | ✅ | ✅ | kubelet, Pod 네트워크 전제 조건 |
| containerd 설치, `SystemdCgroup = true` | ✅ | ✅ | 컨테이너 런타임. cgroup 관리를 kubelet과 맞춤 |
| kubeadm, kubelet, kubectl (같은 버전) + hold | ✅ | ✅ | |
| `/etc/hosts`에 `k8scp` | ✅ | ✅ | API server를 별칭으로 찾음 (나중에 LB로 바꿔도 인증서 유효) |
| `kubeadm init` | ✅ | | 클러스터 생성 (CA, 인증서, static pod, token) |
| kubeconfig 복사 | ✅ | | 관리자 kubectl |
| CNI 적용 | ✅ | | 한 번 적용하면 DaemonSet이 새 노드에도 자동 배포 |
| `kubeadm join` | | ✅ | token + CA 해시로 합류, TLS bootstrap으로 kubelet 인증서 발급 |

```bash
# 공통 (root)
swapoff -a
modprobe overlay; modprobe br_netfilter
cat <<EOF | tee /etc/sysctl.d/kubernetes.conf
net.bridge.bridge-nf-call-ip6tables = 1
net.bridge.bridge-nf-call-iptables = 1   # bridge 트래픽에도 iptables 적용
net.ipv4.ip_forward = 1                  # 노드가 패킷 전달 (Pod 라우팅)
EOF
sysctl --system
# Docker apt 저장소(GPG 키) 등록 후
apt-get install -y containerd.io
containerd config default | tee /etc/containerd/config.toml
sed -i 's/SystemdCgroup = false/SystemdCgroup = true/' /etc/containerd/config.toml
systemctl restart containerd
# pkgs.k8s.io v1.34 저장소(GPG 키) 등록 후
apt-get install -y kubeadm=1.34.2-1.1 kubelet=1.34.2-1.1 kubectl=1.34.2-1.1
apt-mark hold kubeadm kubelet kubectl

# cp
kubeadm init --config=kubeadm-config.yaml --upload-certs --node-name=cp | tee kubeadm-init.out
mkdir -p ~/.kube; sudo cp -i /etc/kubernetes/admin.conf ~/.kube/config; sudo chown $(id -u):$(id -g) ~/.kube/config
kubectl apply -f cilium-cni.yaml
sudo kubeadm token create --print-join-command   # 나중에 join 명령어 다시 만들기

# worker
kubeadm join k8scp:6443 --token <token> --discovery-token-ca-cert-hash sha256:<hash> --node-name=worker
```

```yaml
# kubeadm-config.yaml
apiVersion: kubeadm.k8s.io/v1beta4
kind: ClusterConfiguration
kubernetesVersion: 1.34.2
controlPlaneEndpoint: "k8scp:6443"   # IP 말고 별칭
networking:
  podSubnet: 192.168.0.0/16
```

- `--upload-certs`: control plane 추가용 인증서를 2시간 동안 클러스터에 업로드. 출력의 `--certificate-key`는 비밀.
- init 출력의 join 명령어는 control plane용(`--control-plane --certificate-key`)과 worker용 두 가지.
- Cilium yaml 생성: `helm template cilium cilium/cilium --version 1.19.1 --namespace kube-system`.

## 3. 주요 명령어

★ = CKA에서 자주 씀.

### 노드, taint, 컨테이너

```bash
kubectl get nodes                                                    # ★
kubectl describe node cp                                             # ★ Taints, Conditions, 자원
kubectl taint nodes --all node-role.kubernetes.io/control-plane-     # ★ 제거 (끝의 -)
kubectl taint nodes <node> key=value:NoSchedule                      # ★ 추가 (보강)
sudo crictl config --set runtime-endpoint=unix:///run/containerd/containerd.sock \
  --set image-endpoint=unix:///run/containerd/containerd.sock
sudo crictl ps / images / logs <id>                                  # ★ API server가 죽었을 때 노드에서 확인 (보강)
kubeadm token list
sudo kubeadm config print init-defaults
```

### 조회

```bash
kubectl get pods -A                     # ★ 모든 namespace
kubectl get pod -o wide                 # ★ IP, 노드
kubectl get deploy,pod,svc              # 여러 종류 한 번에
kubectl describe <kind> <name>          # ★ 상세 + Events
kubectl get events
kubectl get deploy nginx -o yaml        # ★ 현재 spec (-o json)
kubectl exec <pod> -- printenv          # ★ Pod 안에서 실행
```

짧은 이름: `po`, `deploy`, `rs`, `svc`, `ep`, `no`, `ns` (목록은 보강). 자동완성: `source <(kubectl completion bash)`.

### 생성, 수정, 삭제

```bash
kubectl create deployment nginx --image=nginx                                    # ★
kubectl create deployment nginx --image=nginx --dry-run=client -o yaml > a.yaml  # ★ YAML 뼈대
kubectl create -f a.yaml
kubectl scale deployment nginx --replicas=3                                      # ★
kubectl delete pod <pod>             # ReplicaSet이 새 Pod를 만든다
kubectl delete deploy nginx          # Service는 따로 지워야 한다
```

`get -o yaml` 결과를 재사용할 때는 `creationTimestamp`, `resourceVersion`, `uid`, `status:` 이하를 지운다.

| 명령 | 방식 | 언제 |
|---|---|---|
| `apply -f` | 이전, 현재, 파일을 비교해 바뀐 부분만 반영 | ★ 일반적인 수정 |
| `edit` | get → 편집기 → 저장 시 반영 | ★ 빠른 수정 |
| `patch` | 일부 필드만 patch | 한 줄 수정 |
| `replace -f --force` | 삭제 후 재생성 | 바꿀 수 없는 필드 수정 |

### Service

```bash
kubectl expose deployment nginx --port=80                # ★ ClusterIP (보강: 강의는 YAML에 containerPort 추가 후 replace --force)
kubectl expose deployment nginx --type=LoadBalancer      # ★ LB + NodePort + ClusterIP
kubectl get svc / kubectl get ep nginx                   # ★
curl <ClusterIP>:80                                      # 노드나 Pod 안에서만
curl <NodeIP>:<NodePort>                                 # 클러스터 밖에서도
```

## 4. 트러블슈팅 메모

- Pending → `kubectl describe pod` → Events의 From(scheduler면 배치 문제, kubelet이면 실행 문제)과 Message 확인. (보강)
- cilium-operator 하나가 Pending: hostNetwork Pod라 같은 노드에 두 개를 띄울 수 없음(포트 충돌). 노드 추가로 해결. (Lab에서 관찰, 원인 분석은 보강)
- CoreDNS가 ContainerCreating에 멈추면 Pod를 지워서 재생성.
- 인터페이스 이름은 환경마다 다르다 (`ens4`, `enp1s0`). `ip -br addr`로 확인.
- Pod 환경 변수의 Service 주소는 Pod 생성 시점 값. Service를 다시 만들면 낡는다 → DNS 이름을 쓴다. (보강)

## 5. 로컬 VM에서 할 때 (보강)

| 항목 | 할 일 |
|---|---|
| 실습 파일 | Course Resources 페이지에서 SOLUTIONS tar 다운로드, 또는 kubeadm-config.yaml 직접 작성 + helm으로 Cilium yaml 생성 |
| VM 사양 | cp: 2 vCPU, 2GB 이상 (4GB 권장). worker: 2 vCPU, 2GB 이상 |
| swap | `/etc/fstab`의 swap 줄 주석 처리 (`swapoff -a`는 재부팅하면 풀림) |
| 커널 모듈 | `/etc/modules-load.d/k8s.conf`에 `overlay`, `br_netfilter` |
| 노드 IP | 고정 IP. `hostname -i`가 127.0.1.1이면 `ip addr`로 확인 |
| podSubnet | 집 공유기 대역(192.168.0.x, 192.168.1.x)과 겹치면 10.244.0.0/16 등으로 변경, Cilium 설정도 맞춤 |
| /etc/hosts | 모든 노드에 `k8scp` |
| 노드 고유성 | VM 복제 시 hostname, MAC, `product_uuid`가 달라야 함 |
| 네트워크 | 두 VM이 서로 통신 가능해야 함. 방화벽을 켜면 6443, 10250, 2379–2380, Cilium VXLAN(UDP 8472) 허용 |
