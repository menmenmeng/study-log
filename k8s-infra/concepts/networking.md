# Kubernetes 네트워크 정리

기본 네트워크 용어(IP, 포트, CIDR, 라우팅, NAT, DNS, veth, 오버레이)는 [cs_basics.md](cs_basics.md#3-네트워크).

## 0. 전체 흐름

```
앱 → http://nginx:80
 ① DNS (CoreDNS)                  nginx → 10.100.61.122   (Service IP)
 ② NAT (kube-proxy/Cilium 규칙)   10.100.61.122 → 192.168.1.5 (Pod IP)
 ③ 라우팅 (CNI)                    192.168.1.x는 worker로    (VXLAN, Node IP로 이동)
 ④ 포트 80                         nginx 프로세스 도착
```

| 컴포넌트 | 역할 |
|---|---|
| CoreDNS | 이름 → Service IP |
| kube-proxy | Service IP → Pod IP 변환 규칙 관리 |
| CNI (Calico, Flannel, Cilium) | Pod에 IP 부여, Pod 간 통신 경로 |

## 1. kube-proxy

- Pod IP는 재시작하면 바뀐다 → 고정 주소로 Service를 둔다.
- kube-proxy는 노드마다 하나씩 떠서(DaemonSet), Service와 EndpointSlice 변화를 감시하고 iptables/IPVS 규칙을 갱신한다.
- 실제 패킷 전달은 커널이 한다. kube-proxy는 규칙만 관리한다.
- CNI는 도로, kube-proxy는 표지판. Cilium처럼 kube-proxy 역할을 대신하는 CNI도 있다.
- Endpoints는 controller-manager가 label selector로 Pod를 찾아 만든다.

## 2. 세 가지 IP

| | 실체 | 위치 | Lab 예 |
|---|---|---|---|
| Node IP | 진짜 | VM/서버의 네트워크 카드 | 10.10.44.109 (`enp1s0`) |
| Pod IP | 진짜 (클러스터 내부에서만 통함) | Pod의 eth0 (veth) | 192.168.0.x (cp), 192.168.1.x (worker) |
| Service IP (ClusterIP) | 가상. 어떤 장치에도 안 붙음 | 노드 커널의 NAT 규칙 안 | 10.100.61.122 |

- podSubnet(192.168.0.0/16)을 노드마다 작은 대역으로 나눠 쓴다.
- ClusterIP로 curl이 되는 이유: 패킷이 노드 커널을 나가기 직전에 규칙이 목적지를 Pod IP로 바꾼다(DNAT). 응답은 다시 ClusterIP로 되돌린다.
- 그 규칙은 클러스터 노드에만 있으므로, ClusterIP는 노드나 Pod 안에서만 닿는다.

노드 간 Pod 통신 (CNI 방식에 따라):
- 오버레이 (Flannel, Cilium 기본 VXLAN): Pod 패킷을 Node IP 패킷으로 감싸서 보낸다.
- 라우팅 (Calico BGP): "192.168.1.0/24는 worker로" 같은 라우팅 규칙으로 보낸다.
- 같은 노드 안에서는 Node IP를 거치지 않는다.

## 3. 커널과 network namespace

- Pod 안에는 커널이 없다. 노드의 커널 하나를 모든 Pod가 공유한다.
- IP는 컴퓨터가 아니라 인터페이스에 붙는다. Pod IP = Pod 안 eth0의 IP.
- 커널은 network namespace별로 인터페이스, 라우팅 표, iptables를 따로 관리한다. Pod 하나 = namespace 하나.
- 모든 프로세스는 어느 namespace 소속인지 정해져 있고, 커널은 그 namespace의 정보만 보여 준다.
- 노드(root namespace)의 라우팅 표에 Pod 대역으로 가는 경로가 있다. 노드는 자기 Pod들의 공유기 역할을 한다.
- 같은 Pod의 컨테이너는 namespace를 공유하므로 `localhost`로 통신한다.
- Kubernetes namespace(`kubectl -n`)와는 다른 개념이다.

### Lab에서 본 Cilium 인터페이스 (cp, `ip a`)

| 인터페이스 | 역할 |
|---|---|
| `lo` | loopback |
| `enp1s0` (10.10.44.109) | Node IP |
| `cilium_host` ↔ `cilium_net` (192.168.0.254) | veth pair. 이 노드 Pod들의 게이트웨이 |
| `cilium_vxlan` | 다른 노드로 가는 Pod 패킷을 감싸는 오버레이 장치 |
| `lxc_health` | Cilium 상태 점검용 |
| `lxcXXXX@ifN ... link-netns cni-...` | Pod로 이어지는 veth의 노드 쪽 끝. `ifN`은 Pod 안 eth0, `cni-...`는 Pod의 namespace |

```
[Pod ns cni-...]  eth0 192.168.0.x
       │ veth
[root ns]         lxcXXXX ─ cilium_host 192.168.0.254 ─ enp1s0 10.10.44.109 → 외부
                                          └ cilium_vxlan → 다른 노드
```

CNI 설치 전에는 `lo`, `enp1s0`만 있다. Pod가 생길 때마다 `lxc...`가 하나씩 생긴다.

### hostNetwork Pod

- `hostNetwork: true`인 Pod는 자기 namespace 없이 노드의 root namespace를 그대로 쓴다. IP = Node IP, veth 없음.
- 예: kube-apiserver, etcd, scheduler, controller-manager, kube-proxy, cilium. 일반 Pod(CoreDNS, 앱)만 veth와 Pod IP를 받는다.
- 노드 포트를 직접 점유하므로 같은 노드에 같은 포트로 두 개를 못 띄운다. 예: cilium-operator replicas 2 → 노드 1대면 하나가 Pending (`didn't have free ports`).
- 일반 Pod는 Pod마다 IP가 달라서 같은 포트를 써도 충돌하지 않는다. 복제본마다 포트를 바꿀 필요 없음.

## 4. 노드 간에 필요한 통신

| 방향 | 포트 | 용도 |
|---|---|---|
| worker → cp | TCP 6443 | kubelet, kube-proxy → API server (join 포함) |
| cp → worker | TCP 10250 | API server → kubelet (`kubectl logs`, `exec`) |
| cp 내부 | TCP 2379–2380 | etcd |
| 노드 ↔ 노드 | UDP 8472 | Cilium VXLAN |

- 네트워크로 닿는 것(라우팅, 방화벽)과 신뢰(token, 인증서)는 별개다. 둘 다 있어야 join이 된다.
- `/etc/hosts`는 이름 → IP만 해 준다. 실제 도달은 네트워크가 연결돼 있어야 한다.

## 5. Service type과 외부 접근

```
LoadBalancer   외부 LB의 External IP   (클라우드 컨트롤러 필요. 없으면 <pending>)
└── NodePort   모든 노드 IP의 30000–32767 포트
    └── ClusterIP   클러스터 내부 가상 IP
```

- NodePort는 모든 노드(cp 포함)에 열린다. kube-proxy가 DaemonSet이라 노드마다 같은 규칙을 넣기 때문. Pod가 없는 노드로 들어와도 Pod가 있는 노드로 전달된다.
- taint와 무관하다. taint는 Pod 배치, NodePort는 네트워크 규칙.
- LoadBalancer가 External IP 없이 `<pending>`이어도 NodePort로는 접속된다.
- 보안: 노드는 사설 네트워크에 두고 앞단 LB만 NodePort로 들어오게 방화벽 설정. `externalTrafficPolicy: Local`이면 Pod가 있는 노드만 응답하고 클라이언트 IP가 보존된다.

```
인터넷 → 클라우드 LB (External IP) → 노드들:NodePort → Pod
```

## 6. 트러블슈팅: Service 접속 불가

```bash
kubectl get endpoints <svc>                           # 비어 있으면 selector/label 불일치 (가장 흔함)
kubectl get pods -n kube-system -l k8s-app=kube-proxy
kubectl logs -n kube-system <kube-proxy-pod>
nc -zv <host> <port>                                  # 포트 도달 확인
```

## 7. 실습 명령어

```bash
ip -br addr / ip route              # 인터페이스, 라우팅
ip netns / lsns -t net              # network namespace 목록
iptables -t nat -L | grep <svc>     # kube-proxy 규칙
kubectl get pods -A -o wide         # hostNetwork Pod는 IP가 Node IP
kubectl exec -it <pod> -- ip addr
nslookup <svc>
```

## 8. 다음에 볼 것

- [ ] iptables DNAT 규칙 직접 읽기
- [ ] NetworkPolicy
- [ ] Ingress / Gateway API
