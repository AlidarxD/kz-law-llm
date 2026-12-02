"""Static checks of deploy/k8s: references between objects resolve and every pod meets the
"restricted" Pod Security Standard the namespace enforces. The CI `k8s` job additionally
deploys the kind overlay into a real cluster."""

import re
from pathlib import Path

import pytest
import yaml

K8S = Path(__file__).resolve().parents[1] / "deploy" / "k8s"
BASE = K8S / "base"


def load_base() -> list[dict]:
    kustomization = yaml.safe_load((BASE / "kustomization.yaml").read_text())
    docs = []
    for name in kustomization["resources"]:
        docs += [d for d in yaml.safe_load_all((BASE / name).read_text()) if d]
    return docs


DOCS = load_base()
KUSTOMIZATION = yaml.safe_load((BASE / "kustomization.yaml").read_text())


def by_kind(kind: str) -> list[dict]:
    return [d for d in DOCS if d["kind"] == kind]


def pod_specs() -> list[tuple[str, dict, dict]]:
    """(name, pod metadata, pod spec) for every workload."""
    out = []
    for d in DOCS:
        if d["kind"] in ("Deployment", "StatefulSet"):
            t = d["spec"]["template"]
            out.append((d["metadata"]["name"], t["metadata"], t["spec"]))
        elif d["kind"] == "CronJob":
            t = d["spec"]["jobTemplate"]["spec"]["template"]
            out.append((d["metadata"]["name"], t["metadata"], t["spec"]))
    return out


def matches(selector: dict, labels: dict) -> bool:
    return all(labels.get(k) == v for k, v in selector.items())


def test_no_duplicate_object_names():
    keys = [(d["kind"], d["metadata"]["name"]) for d in DOCS]
    assert len(keys) == len(set(keys))


def test_workload_selectors_match_their_pod_labels():
    for d in by_kind("Deployment") + by_kind("StatefulSet"):
        selector = d["spec"]["selector"]["matchLabels"]
        assert matches(selector, d["spec"]["template"]["metadata"]["labels"]), d["metadata"]["name"]


def test_every_service_selects_a_pod_and_a_named_port():
    pods = pod_specs()
    for svc in by_kind("Service"):
        targets = [(m, s) for _, m, s in pods if matches(svc["spec"]["selector"], m["labels"])]
        assert targets, f"service {svc['metadata']['name']} selects no pod"
        port_names = {
            p.get("name") for _, s in targets for c in s["containers"] for p in c.get("ports", [])
        }
        for port in svc["spec"]["ports"]:
            assert port["targetPort"] in port_names


def test_volumes_config_and_secrets_resolve():
    claims = {d["metadata"]["name"] for d in by_kind("PersistentVolumeClaim")}
    configmaps = {g["name"] for g in KUSTOMIZATION.get("configMapGenerator", [])}
    for name, _, spec in pod_specs():
        for v in spec.get("volumes", []):
            if "persistentVolumeClaim" in v:
                assert v["persistentVolumeClaim"]["claimName"] in claims, name
        mounted = {v["name"] for v in spec.get("volumes", [])}
        for c in spec["containers"]:
            for m in c.get("volumeMounts", []):
                templates = {
                    t["metadata"]["name"]
                    for d in by_kind("StatefulSet")
                    for t in d["spec"].get("volumeClaimTemplates", [])
                }
                assert m["name"] in mounted | templates, f"{name}: {m['name']}"
            for ref in c.get("envFrom", []):
                if "configMapRef" in ref:
                    assert ref["configMapRef"]["name"] in configmaps
                if "secretRef" in ref:  # created out of band; must not block startup
                    assert ref["secretRef"].get("optional") is True


def test_cluster_urls_point_at_existing_services():
    services = {s["metadata"]["name"]: s for s in by_kind("Service")}
    literals = dict(x.split("=", 1) for x in KUSTOMIZATION["configMapGenerator"][0]["literals"])
    for key in ("KZLAW_QDRANT_URL", "KZLAW_REDIS_URL"):
        host, port = re.match(r"\w+://([\w-]+):(\d+)", literals[key]).groups()
        assert int(port) in {p["port"] for p in services[host]["spec"]["ports"]}, key


@pytest.mark.parametrize("name,meta,spec", pod_specs(), ids=[p[0] for p in pod_specs()])
def test_pods_meet_the_restricted_pod_security_standard(name, meta, spec):
    psc = spec["securityContext"]
    assert psc["runAsNonRoot"] is True
    assert psc["seccompProfile"]["type"] == "RuntimeDefault"
    assert spec.get("automountServiceAccountToken") is False
    for c in spec["containers"]:
        sc = c["securityContext"]
        assert sc["allowPrivilegeEscalation"] is False
        assert sc["capabilities"]["drop"] == ["ALL"]
        assert "memory" in c["resources"]["limits"]
        assert ":latest" not in c["image"]


def test_api_probes_hpa_and_pdb_target_the_api():
    api = next(d for d in by_kind("Deployment") if d["metadata"]["name"] == "api")
    container = api["spec"]["template"]["spec"]["containers"][0]
    for probe in ("startupProbe", "livenessProbe", "readinessProbe"):
        assert container[probe]["httpGet"]["path"] == "/healthz"
    hpa = by_kind("HorizontalPodAutoscaler")[0]
    assert hpa["spec"]["scaleTargetRef"]["name"] == "api"
    pdb = by_kind("PodDisruptionBudget")[0]
    assert matches(
        pdb["spec"]["selector"]["matchLabels"], api["spec"]["template"]["metadata"]["labels"]
    )


def test_network_policies_cover_every_workload():
    policies = by_kind("NetworkPolicy")
    assert any(p["spec"]["podSelector"] == {} for p in policies), "default deny missing"
    for name, meta, _ in pod_specs():
        if meta["labels"].get("app.kubernetes.io/component") == "ingest-trigger":
            continue  # makes no inbound connections
        assert (
            any(
                p["spec"]["podSelector"]
                and matches(p["spec"]["podSelector"]["matchLabels"], meta["labels"])
                for p in policies
            )
            or name == "worker"
        ), f"{name} has no ingress policy"


def test_overlay_patches_target_existing_objects():
    names = {(d["kind"], d["metadata"]["name"]) for d in DOCS}
    for overlay in ("kind", "prod"):
        k = yaml.safe_load((K8S / "overlays" / overlay / "kustomization.yaml").read_text())
        assert k["resources"] == ["../../base"]
        for patch in k.get("patches", []):
            target = patch["target"]
            pattern = re.compile(f"^(?:{target['name']})$")
            hits = [n for kind, n in names if kind == target["kind"] and pattern.match(n)]
            assert hits, f"{overlay}: patch target {target} matches nothing"


def test_cronjob_uses_a_key_the_secret_provides():
    cron = by_kind("CronJob")[0]
    env = cron["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]["env"]
    key = env[0]["valueFrom"]["secretKeyRef"]["key"]
    kind = yaml.safe_load((K8S / "overlays" / "kind" / "kustomization.yaml").read_text())
    literals = kind["secretGenerator"][0]["literals"]
    assert any(lit.startswith(key + "=") for lit in literals)


def test_each_overlay_pins_the_app_image():
    assert "images" not in KUSTOMIZATION  # an overlay rename would no longer match
    for overlay, tag in (("kind", "ci"), ("prod", None)):
        k = yaml.safe_load((K8S / "overlays" / overlay / "kustomization.yaml").read_text())
        (image,) = [i for i in k["images"] if i["name"] == "kz-law-llm"]
        assert image["newTag"] not in ("", "latest")
        if tag:
            assert image["newTag"] == tag
