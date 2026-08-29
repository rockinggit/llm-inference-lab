# Deploying the inference service on Kubernetes

Running the FastAPI inference service (`../mps-serving`) on Kubernetes as a Deployment +
Service, tested locally on a [kind](https://kind.sigs.k8s.io/) cluster.

## What's here

- **`llm-serve.yaml`** — the manifest: a Deployment (the service + readiness probe +
  resource limits) and a Service (stable in-cluster address, load-balances to the pods).

## Concepts demonstrated

- **Deployment / Pod / Service / ReplicaSet** — declarative infra-as-code via
  `kubectl apply`; the Deployment maintains the desired replica count and self-heals.
- **Labels & selectors** — the Service routes to pods by matching `app: llm-serve`.
- **Readiness probe** — the pod is not marked `Ready` (and receives no traffic) until
  `GET /` responds, i.e. until the model has finished loading. This closes the
  "container `Running` but app not actually ready" gap.
- **Rolling updates** — re-applying the manifest brings up a new pod and waits for it to
  pass readiness *before* terminating the old one -> zero downtime.
- **Resource requests/limits** — guardrails so a single pod can't starve the node (or, on
  an under-resourced cluster, the control plane).

## Run it locally (kind)

```bash
# cluster
kind create cluster --name learn

# build the service image and load it into the cluster (no registry needed for kind)
docker build -t llm-serve:local ../mps-serving
kind load docker-image llm-serve:local --name learn

# deploy
kubectl apply -f llm-serve.yaml
kubectl get pods -w            # watch it go ContainerCreating -> Running -> 1/1 Ready

# reach it
kubectl port-forward service/llm-serve 8000:8000
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Write two sentences about the ocean.", "max_new_tokens": 60}'
```

## Notes

- **Local = CPU.** A kind cluster has no GPU, so the container runs the model on CPU. A
  small model (`Qwen2.5-0.5B-Instruct`) is used here so it loads quickly and fits the
  cluster's memory. GPU scheduling on a real cluster is a separate step.
- **The kind workflow** for any code change is: edit -> `docker build` -> `kind load` ->
  `kubectl rollout restart` (or `apply`). Rebuilding alone is not enough — kind holds its
  own copy of the image, so it must be reloaded.
- **`imagePullPolicy: IfNotPresent`** is required for the kind-loaded image; without it,
  Kubernetes tries to pull from a registry and fails with `ErrImagePull`.
