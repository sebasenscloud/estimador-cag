"""Corpus histórico con granularidad de TAREA, generado y (opcional) ingerido (Sesión 9).

El corpus de la Sesión 8 (`data/budgets_sample.json`) es grueso: un chunk por
COMPONENTE de presupuesto («Cart and checkout service · 140 h»). La estimación
de la Sesión 9 desglosa el proyecto en módulos → tareas, así que para
fundamentar cada tarea hace falta evidencia histórica del MISMO tamaño.

Este script sintetiza proyectos históricos realistas, cada uno dividido en
MÓDULOS funcionales y, dentro de cada módulo, TAREAS concretas con horas. Cada
tarea es un `BudgetComponent` con su `module`, así el chunker estructural de
siempre emite un chunk por tarea. La generación es offline y DETERMINÍSTICA
(semilla fija): correrlo de nuevo da el mismo corpus y la ingesta idempotente
(409 = ya está) nunca duplica.

    # 1. solo generar data/task_corpus.json (para revisarlo antes de ingerir)
    uv run python -m scripts.build_task_corpus --generate-only

    # 2. generar + ingerir en pgvector (necesita la API levantada y OPENAI_API_KEY)
    uv run uvicorn app.main:app --port 8000          # en otra terminal
    uv run python -m scripts.build_task_corpus --ingest

    # 3. ingerir el JSON ya generado, sin regenerarlo
    uv run python -m scripts.build_task_corpus --ingest-only

Se borra en cualquier momento (va marcado con su propio document_type):

    DELETE FROM documents WHERE document_type = 'historical_task_breakdown';

Los textos de las tareas van en inglés técnico, el mismo registro que el resto
del corpus. Basado en scripts/build_task_corpus.py del curso (session_09_live).
"""

import argparse
import json
import random
import sys
from pathlib import Path

import httpx

from app.config import settings

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "task_corpus.json"
INGEST_PATH = "/api/v1/embeddings/ingest"
DOCUMENT_TYPE = "historical_task_breakdown"
CHUNK_TYPE = "historical_task"  # = HISTORICAL_TASK en store/repository.py
DEFAULT_SEED = 90
DEFAULT_COUNT = 12

# --- Plantillas de tareas -------------------------------------------------
# Cada plantilla: (nombre, descripción, tecnologías posibles, (horas mín, máx),
# complejidad). Hay módulos comunes a todos los sectores y bloques propios de
# cada sector. Una tarea = un BudgetComponent con su `module`.

Template = tuple[str, str, list[str], tuple[int, int], str]

COMMON_MODULES: dict[str, list[Template]] = {
    "Authentication & Access": [
        (
            "OAuth2 / OIDC login",
            "Authorization-code flow with refresh tokens and session handling.",
            ["python", "postgresql", "redis"],
            (24, 56),
            "high",
        ),
        (
            "Role-based access control",
            "Roles, permissions and policy checks across the API.",
            ["python", "postgresql"],
            (16, 40),
            "medium",
        ),
        (
            "SSO integration",
            "SAML/OIDC single sign-on against the client identity provider.",
            ["python", "saml"],
            (16, 32),
            "medium",
        ),
        (
            "Password & MFA flows",
            "Reset, lockout and TOTP-based multi-factor authentication.",
            ["python", "redis"],
            (12, 28),
            "medium",
        ),
    ],
    "Data & Integrations": [
        (
            "Third-party API integration",
            "Resilient client with retries, backoff and idempotency.",
            ["python", "httpx"],
            (16, 40),
            "medium",
        ),
        (
            "ETL / data sync job",
            "Scheduled extract-transform-load between systems.",
            ["python", "airflow", "postgresql"],
            (24, 56),
            "high",
        ),
        (
            "Webhook ingestion",
            "Signed-webhook receiver with replay protection.",
            ["python", "redis"],
            (12, 24),
            "low",
        ),
        (
            "Reporting data model",
            "Star-schema tables and aggregation views for analytics.",
            ["postgresql", "dbt"],
            (16, 40),
            "medium",
        ),
    ],
    "Frontend / UX": [
        (
            "Core SPA scaffolding",
            "App shell, routing, state management and design system.",
            ["typescript", "react"],
            (24, 48),
            "medium",
        ),
        (
            "Dashboard & charts",
            "Operational dashboard with filters and exportable charts.",
            ["typescript", "react", "d3"],
            (24, 56),
            "high",
        ),
        (
            "Form flows & validation",
            "Multi-step forms with client and server validation.",
            ["typescript", "react"],
            (12, 32),
            "medium",
        ),
        (
            "Accessibility & i18n",
            "WCAG pass and internationalisation of the UI.",
            ["typescript"],
            (12, 24),
            "low",
        ),
    ],
    "Infrastructure & DevOps": [
        (
            "CI/CD pipeline",
            "Build, test and deploy pipeline with environments.",
            ["docker", "github_actions"],
            (16, 36),
            "medium",
        ),
        (
            "IaC provisioning",
            "Infrastructure-as-code for the cloud footprint.",
            ["terraform", "aws"],
            (24, 48),
            "high",
        ),
        (
            "Observability stack",
            "Structured logs, metrics and alerting.",
            ["prometheus", "grafana"],
            (16, 32),
            "medium",
        ),
        (
            "Container orchestration",
            "Kubernetes manifests, autoscaling and rollout strategy.",
            ["kubernetes", "docker"],
            (24, 56),
            "high",
        ),
    ],
    "Security & Compliance": [
        (
            "Audit logging",
            "Tamper-evident audit trail of sensitive operations.",
            ["python", "postgresql"],
            (12, 28),
            "medium",
        ),
        (
            "Data encryption",
            "Encryption at rest and in transit, key rotation.",
            ["python", "kms"],
            (12, 32),
            "medium",
        ),
        (
            "Pentest remediation",
            "Fixing findings from a third-party security review.",
            ["python"],
            (16, 40),
            "high",
        ),
    ],
    "QA & Testing": [
        (
            "Automated test suite",
            "Unit and integration coverage for the core flows.",
            ["pytest"],
            (24, 56),
            "medium",
        ),
        (
            "End-to-end tests",
            "Browser-level E2E of the critical user journeys.",
            ["playwright"],
            (16, 36),
            "medium",
        ),
        (
            "Load & performance testing",
            "Throughput and latency benchmarks under load.",
            ["k6"],
            (12, 28),
            "medium",
        ),
    ],
    "Project Management": [
        (
            "Discovery & requirements",
            "Workshops, scope definition and acceptance criteria.",
            ["confluence"],
            (16, 40),
            "low",
        ),
        (
            "Coordination & reporting",
            "Sprint ceremonies, stakeholder reporting and risk tracking.",
            ["jira"],
            (24, 60),
            "low",
        ),
    ],
}

SECTOR_MODULES: dict[str, dict[str, list[Template]]] = {
    "finance": {
        "Payments & Billing": [
            (
                "Payment gateway integration",
                "Card payments via a PSP with 3-D Secure.",
                ["python", "stripe"],
                (24, 56),
                "high",
            ),
            (
                "Ledger & reconciliation",
                "Double-entry ledger and daily reconciliation.",
                ["python", "postgresql"],
                (32, 72),
                "high",
            ),
            (
                "Subscription billing",
                "Plans, proration and dunning for recurring billing.",
                ["python", "stripe"],
                (24, 48),
                "medium",
            ),
        ],
        "Regulatory Reporting": [
            (
                "KYC / AML onboarding",
                "Identity verification and sanction-list screening.",
                ["python", "onfido"],
                (32, 64),
                "high",
            ),
            (
                "Regulatory report export",
                "Scheduled regulator-format report generation.",
                ["python", "postgresql"],
                (16, 40),
                "medium",
            ),
        ],
    },
    "ecommerce": {
        "Catalog & Search": [
            (
                "Product catalog model",
                "Categories, variants and inventory tracking.",
                ["python", "postgresql"],
                (24, 48),
                "medium",
            ),
            (
                "Faceted search",
                "Search with filters, facets and relevance tuning.",
                ["elasticsearch"],
                (24, 56),
                "high",
            ),
        ],
        "Checkout & Cart": [
            (
                "Cart & checkout flow",
                "Cart, address, shipping and payment steps.",
                ["typescript", "react", "stripe"],
                (24, 56),
                "high",
            ),
            (
                "Promotions & coupons",
                "Discount rules, coupons and loyalty points.",
                ["python", "redis"],
                (16, 36),
                "medium",
            ),
            (
                "Order management",
                "Order lifecycle, fulfilment and returns.",
                ["python", "postgresql"],
                (24, 48),
                "medium",
            ),
        ],
    },
    "healthcare": {
        "Clinical Records": [
            (
                "Patient records (EHR)",
                "Encrypted patient records with access controls.",
                ["python", "postgresql"],
                (32, 72),
                "high",
            ),
            (
                "HL7 / FHIR integration",
                "Interoperability with hospital systems via FHIR.",
                ["python", "fhir"],
                (32, 64),
                "high",
            ),
        ],
        "Scheduling": [
            (
                "Appointment scheduling",
                "Calendars, availability and reminders.",
                ["python", "postgresql"],
                (24, 48),
                "medium",
            ),
            (
                "Telemedicine session",
                "Video consultation with waiting room.",
                ["typescript", "webrtc"],
                (24, 56),
                "high",
            ),
        ],
    },
    "industrial": {
        "Telemetry & IoT": [
            (
                "Device telemetry ingestion",
                "High-throughput sensor data ingestion.",
                ["python", "kafka"],
                (32, 64),
                "high",
            ),
            (
                "Time-series storage",
                "Downsampling and retention of time-series data.",
                ["timescaledb"],
                (16, 40),
                "medium",
            ),
        ],
        "Operations": [
            (
                "Production scheduling",
                "Job scheduling and shop-floor sequencing.",
                ["python", "postgresql"],
                (24, 56),
                "high",
            ),
            (
                "Predictive maintenance",
                "Anomaly detection on equipment signals.",
                ["python", "scikit_learn"],
                (24, 48),
                "high",
            ),
        ],
    },
}

SECTOR_TECH = {
    "finance": "ruby_on_rails",
    "ecommerce": "django",
    "healthcare": "python_fastapi",
    "industrial": "java_spring",
}
SECTOR_COUNTRY = {
    "finance": "DE",
    "ecommerce": "ES",
    "healthcare": "FR",
    "industrial": "US",
}
CLIENT_PREFIX = {
    "finance": ["NordBank", "PagoSeguro", "FinNova", "CapitalFlow"],
    "ecommerce": ["ShopHub", "MercadoVivo", "CartLabs", "TiendaUno"],
    "healthcare": ["SaludRed", "MediCore", "ClinicaPlus", "VitalCare"],
    "industrial": ["IndusTech", "FabricaSmart", "MaqExpert", "PlantaCore"],
}
ABBREV = {
    "Authentication & Access": "AUTH",
    "Data & Integrations": "DATA",
    "Frontend / UX": "FE",
    "Infrastructure & DevOps": "INFRA",
    "Security & Compliance": "SEC",
    "QA & Testing": "QA",
    "Project Management": "PM",
    "Payments & Billing": "PAY",
    "Regulatory Reporting": "REG",
    "Catalog & Search": "CAT",
    "Checkout & Cart": "CHK",
    "Clinical Records": "EHR",
    "Scheduling": "SCH",
    "Telemetry & IoT": "IOT",
    "Operations": "OPS",
}


def _modules_for(sector: str) -> dict[str, list[Template]]:
    """Módulos comunes + los propios del sector."""
    return {**COMMON_MODULES, **SECTOR_MODULES[sector]}


def _build_project(rng: random.Random, index: int) -> dict:
    """Un proyecto histórico como dict con la forma de `Budget` (tareas = componentes)."""
    sector = rng.choice(list(SECTOR_MODULES))
    year = rng.choice([2022, 2023, 2024, 2025])
    catalog = _modules_for(sector)

    # Siempre los módulos del sector; de los comunes, un subconjunto al azar.
    sector_modules = list(SECTOR_MODULES[sector])
    common_pick = rng.sample(
        list(COMMON_MODULES), k=rng.randint(4, len(COMMON_MODULES))
    )
    chosen_modules = sector_modules + [
        m for m in common_pick if m not in sector_modules
    ]

    components: list[dict] = []
    counters: dict[str, int] = {}
    for module in chosen_modules:
        templates = catalog[module]
        k = min(len(templates), rng.randint(2, 4))
        for name, desc, tech, (lo, hi), complexity in rng.sample(templates, k=k):
            counters[module] = counters.get(module, 0) + 1
            tech_stack = rng.sample(tech, k=rng.randint(1, len(tech)))
            components.append(
                {
                    "component_id": f"{ABBREV[module]}-{counters[module]:03d}",
                    "name": name,
                    "description": desc,
                    "module": module,
                    "tech_stack": tech_stack,
                    "estimated_hours": rng.randint(lo, hi),
                    "complexity": complexity,
                    "dependencies": [],
                }
            )

    client = rng.choice(CLIENT_PREFIX[sector])
    summary_modules = ", ".join(chosen_modules[:3]).lower()
    return {
        "budget_id": f"TASK-{year}-{index:04d}",
        "client_metadata": {
            "name": f"{client} {rng.choice(['GmbH', 'S.L.', 'Inc.', 'SAS'])}",
            "sector": sector,
            "country": SECTOR_COUNTRY[sector],
        },
        "project_summary": f"{sector.capitalize()} platform covering {summary_modules}",
        "main_technology": SECTOR_TECH[sector],
        "year": year,
        "total_estimated_hours": sum(c["estimated_hours"] for c in components),
        "components": components,
    }


def generate_corpus(count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED) -> list[dict]:
    """`count` proyectos históricos, determinísticos para una `seed`.

    Cada proyecto valida contra el schema `Budget`, así se manda tal cual a
    `POST /api/v1/embeddings/ingest`.
    """
    rng = random.Random(seed)
    return [_build_project(rng, i + 1) for i in range(count)]


def summarize(corpus: list[dict]) -> str:
    """Una línea por sector: proyectos, tareas y rango de horas por tarea."""
    lines = []
    for sector in SECTOR_MODULES:
        projects = [p for p in corpus if p["client_metadata"]["sector"] == sector]
        hours = [c["estimated_hours"] for p in projects for c in p["components"]]
        if hours:
            lines.append(
                f"  {sector:<11} {len(projects):>2} proyectos · {len(hours):>3} tareas · "
                f"{min(hours)}–{max(hours)} h por tarea"
            )
    return "\n".join(lines)


# --- Ingesta --------------------------------------------------------------


def ingest_payload(project: dict) -> dict:
    """Body de la ingesta: un documento por proyecto, chunks marcados como tareas."""
    return {
        "source_path": f"data/task_corpus.json::{project['budget_id']}",
        "document_type": DOCUMENT_TYPE,
        "chunk_type": CHUNK_TYPE,
        "content": project,
    }


def ingest_corpus(corpus: list[dict], base_url: str) -> tuple[int, int]:
    """Ingiere cada proyecto; 409 = ya estaba (idempotente). Devuelve (nuevos, salteados)."""
    created = skipped = 0
    with httpx.Client(base_url=base_url, timeout=120.0) as client:
        for project in corpus:
            response = client.post(INGEST_PATH, json=ingest_payload(project))
            if response.status_code == 200:
                created += 1
            elif response.status_code == 409:
                skipped += 1
            else:
                raise RuntimeError(
                    f"falló la ingesta de {project['budget_id']}: "
                    f"{response.status_code} {response.text[:200]}"
                )
    return created, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--count", type=int, default=DEFAULT_COUNT, help="Cantidad de proyectos."
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Semilla (reproducible)."
    )
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Ruta del JSON.")
    parser.add_argument(
        "--base-url",
        default=settings.estimator_api_url,
        help="URL de la API del estimador.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--generate-only", action="store_true", help="Solo escribir el JSON."
    )
    mode.add_argument("--ingest", action="store_true", help="Generar e ingerir.")
    mode.add_argument(
        "--ingest-only", action="store_true", help="Ingerir el JSON existente."
    )
    args = parser.parse_args(argv)

    if args.ingest_only:
        corpus = json.loads(args.out.read_text(encoding="utf-8"))
        print(f"Leídos {len(corpus)} proyectos de {args.out}")
    else:
        corpus = generate_corpus(count=args.count, seed=args.seed)
        args.out.write_text(
            json.dumps(corpus, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        tasks = sum(len(p["components"]) for p in corpus)
        print(f"Escritos {len(corpus)} proyectos / {tasks} tareas → {args.out}")
        print(summarize(corpus))

    if not (args.ingest or args.ingest_only):
        print("(solo generación; pasá --ingest para cargarlo en pgvector)")
        return 0

    try:
        created, skipped = ingest_corpus(corpus, args.base_url)
    except (httpx.TransportError, RuntimeError) as error:
        print(f"ERROR: {error}. ¿Está la API en {args.base_url}?", file=sys.stderr)
        return 1
    print(f"Ingesta: {created} nuevos, {skipped} ya estaban (chunk_type={CHUNK_TYPE}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
