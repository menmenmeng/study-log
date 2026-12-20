# Kubernetes 네트워크 정리

## 0. 전체 흐름

```
앱 → http://jupyter:8888
 ① DNS (CoreDNS)        jupyter → 10.96.0.50     (Service IP)
 ② NAT (kube-proxy 규칙) 10.96.0.50 → 10.244.2.7  (Pod IP)
 ③ 라우팅 (CNI)          10.244.2.7은 worker2로    (Node IP로 이동)
 ④ 포트 8888             JupyterLab 프로세스 도착
```

| 컴포넌트 | 역할 |
|---|---|
| CoreDNS | 이름 → Service IP |
| kube-proxy | Service IP → Pod IP 변환 규칙 관리 |
| CNI (Calico, Flannel, Cilium) | Pod에 IP 부여, Pod 간 통신 경로 |

## 1. 기본 개념

| 개념 | 뜻 |
|---|---|
| IP | 네트워크 인터페이스마다 붙는 주소 |
| 포트 | 한 IP 안에서 어느 프로그램인지 (웹 80/443, SSH 22) |
| CIDR | 주소 범위. `10.244.0.0/16` = 10.244.x.x 전부 |
| 라우팅 | 목적지별로 어디로 보낼지 정한 규칙 |
| NAT | 패킷의 주소를 바꿔 쓰는 것 |
| DNS | 이름 → IP |

## 2. kube-proxy

- Pod IP는 재시작하면 바뀐다 → 고정 주소로 Service를 둔다.
- Service IP는 어디에도 붙어 있지 않은 가상 IP다.
- kube-proxy는 노드마다 하나씩 떠서(DaemonSet), Service와 Pod 목록 변화를 감시하고 iptables/IPVS 규칙을 갱신한다.
- 실제 패킷 전달은 커널이 한다. kube-proxy는 규칙만 관리한다.
- CNI는 도로, kube-proxy는 표지판. Cilium처럼 kube-proxy를 대체하는 CNI도 있다.

## 3. 세 가지 IP

| | 실체 | 위치 |
|---|---|---|
| Node IP | 진짜 | VM/서버의 네트워크 카드 |
| Pod IP | 진짜 (클러스터 내부에서만 통함) | Pod의 가상 카드(veth) |
| Service IP | 가상 | iptables 규칙 안에만 존재 |

노드 간 Pod 통신 (CNI 방식에 따라):
- 오버레이 (Flannel VXLAN): Pod 패킷을 Node IP 패킷으로 감싸서 보낸다.
- 라우팅 (Calico BGP): "10.244.2.0/24는 worker2로" 같은 라우팅 규칙으로 보낸다.
- 같은 노드 안에서는 Node IP를 거치지 않는다.

## 4. 커널과 network namespace

- Pod 안에는 커널이 없다. 노드의 커널 하나를 모든 Pod가 공유한다. (VM은 각자 커널이 있다.)
- IP는 컴퓨터가 아니라 인터페이스에 붙는다. Pod IP = Pod 안 eth0의 IP.
- 커널은 network namespace별로 인터페이스, 라우팅 표, iptables를 따로 관리한다. Pod 하나 = namespace 하나.
- 모든 프로세스는 어느 namespace 소속인지 정해져 있고, 커널은 그 namespace의 정보만 보여 준다.
  - 노드에서 `ip addr` → eth0, cni0, veth 여러 개
  - Pod 안에서 `ip addr` → eth0(Pod IP) 하나
- 노드(root namespace)의 라우팅 표에 Pod 대역으로 가는 경로가 있다. 노드는 자기 Pod들의 공유기 역할을 한다.
- veth pair: Pod의 eth0과 노드의 vethXXX를 잇는 가상 케이블. 노드 쪽 끝은 cni0(가상 스위치)에 연결된다.
- 같은 Pod의 컨테이너는 namespace를 공유하므로 `localhost`로 통신한다.
- Kubernetes namespace(`kubectl -n`)와는 다른 개념이다.

```
[Pod A ns] eth0 10.244.1.12
     │ veth
[root ns]  vethXXX ─ cni0 ─ eth0 192.168.56.11 → 외부
```

## 5. 트러블슈팅: Service 접속 불가

```bash
kubectl get endpoints <svc>                           # 비어 있으면 selector/label 불일치
kubectl get pods -n kube-system -l k8s-app=kube-proxy
kubectl logs -n kube-system <kube-proxy-pod>
```

## 6. 실습 명령어

```bash
ip addr / ip route                  # 인터페이스, 라우팅
ip netns / lsns -t net              # network namespace 목록
iptables -t nat -L | grep <svc>     # kube-proxy 규칙
kubectl exec -it <pod> -- ip addr
nslookup <svc>
```

## 7. 다음에 볼 것

- [ ] iptables DNAT 규칙 직접 읽기
- [ ] Flannel vs Calico 비교
- [ ] NetworkPolicy
- [ ] Ingress / Gateway API
