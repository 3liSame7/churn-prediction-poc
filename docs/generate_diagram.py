"""
Generate the architecture diagram as a PNG file.
Run: python docs/generate_diagram.py
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def draw_architecture():
    fig, ax = plt.subplots(1, 1, figsize=(22, 14))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 14)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    # ── colour palette ──────────────────────────────────────────────
    c_frontend = '#E8F4FD'
    c_api      = '#D4E6F1'
    c_pipeline = '#FADBD8'
    c_ml       = '#D5F5E3'
    c_external = '#FCF3CF'
    c_db       = '#F5EEF8'
    c_session  = '#FDE9D9'
    c_cache    = '#E8DAEF'
    border     = '#2C3E50'

    # ── helpers ─────────────────────────────────────────────────────
    def box(x, y, w, h, text, color, fontsize=10, bold=False):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.15",
            facecolor=color, edgecolor=border, linewidth=1.5,
        )
        ax.add_patch(rect)
        weight = 'bold' if bold else 'normal'
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
                fontsize=fontsize, fontweight=weight, wrap=True)

    def arrow(x1, y1, x2, y2, label='', color='#2C3E50', lw=1.5,
              label_dx=0.0, label_dy=0.15):
        ax.annotate(
            '', xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle='->', color=color, lw=lw),
        )
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx + label_dx, my + label_dy, label,
                    fontsize=8, color='#555', ha='center')

    def dashed_arrow(x1, y1, x2, y2, label='', color='#888',
                     label_dx=0.0, label_dy=0.2):
        ax.annotate(
            '', xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle='->', color=color, lw=1.2,
                            linestyle='dashed'),
        )
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx + label_dx, my + label_dy, label,
                    fontsize=8, color='#888', ha='center')

    # ── title ───────────────────────────────────────────────────────
    ax.text(10, 13.4, 'Churn Prediction PoC — Architecture',
            ha='center', fontsize=18, fontweight='bold', color=border)

    # ═══════════════════════════════════════════════════════════════
    # ROW 1 (y ≈ 12) – Streamlit Frontend
    # ═══════════════════════════════════════════════════════════════
    box(0.5, 11.5, 4.5, 1.2,
        'Streamlit Frontend\n(Marketing Team)', c_frontend, 12, True)
    box(5.8, 11.7, 2.6, 0.8, 'Chat Page', c_frontend, 9)
    box(8.8, 11.7, 2.8, 0.8, 'Manual Predict', c_frontend, 9)
    box(12.0, 11.7, 2.6, 0.8, 'Dashboard', c_frontend, 9)

    # ═══════════════════════════════════════════════════════════════
    # ROW 2 (y ≈ 9.8) – FastAPI + Session Store
    # ═══════════════════════════════════════════════════════════════
    box(1.0, 9.6, 3.5, 1.0, 'FastAPI Server', c_api, 12, True)
    box(5.2, 9.6, 2.2, 1.0, 'GET /health', c_api, 9)
    box(7.8, 9.6, 2.5, 1.0, 'POST /predict', c_api, 9)
    box(10.7, 9.6, 2.3, 1.0, 'POST /chat', c_api, 9)
    box(14.0, 9.6, 2.8, 1.0, 'Session Store', c_session, 10, True)

    # ═══════════════════════════════════════════════════════════════
    # ROW 3 (y ≈ 7.8) – In-Memory Cache (centred)
    # ═══════════════════════════════════════════════════════════════
    box(7.5, 7.8, 3.8, 0.9,
        'In-Memory Cache\n(TTL + LRU)', c_cache, 10, True)

    # ═══════════════════════════════════════════════════════════════
    # ROW 4 (y ≈ 6.2) – Intent Router
    # ═══════════════════════════════════════════════════════════════
    box(7.0, 6.0, 4.2, 1.0,
        'Intent Router\n(LLM Classification)', c_pipeline, 11, True)

    # ═══════════════════════════════════════════════════════════════
    # ROW 5 (y ≈ 3.5–4.5) – Two pipelines
    # ═══════════════════════════════════════════════════════════════
    # -- Prediction pipeline (left) --
    box(0.5, 4.0, 4.0, 1.0,
        'Feature Extractor\n(LLM → JSON)', c_pipeline, 10)
    box(0.5, 2.3, 4.0, 1.0,
        'Churn Predictor\n(sklearn Pipeline)', c_ml, 11, True)
    box(0.5, 0.6, 4.0, 1.0,
        'Response Formatter\n(LLM → Marketing Brief)', c_pipeline, 10)

    # -- Analytics pipeline (right) --
    box(13.5, 4.0, 4.0, 1.0,
        'SQL Agent\n(LangChain)', c_pipeline, 10)
    box(13.5, 2.3, 4.0, 1.0,
        'SQLite (in-memory)\nCustomer Data', c_db, 10)

    # ═══════════════════════════════════════════════════════════════
    # ROW 6 (y ≈ 0.6–2.3) – ML artefacts + External LLM
    # ═══════════════════════════════════════════════════════════════
    box(5.5, 2.3, 4.5, 1.0,
        'Feature Engineering\n(8 engineered features)', c_ml, 10)
    box(5.5, 0.6, 4.5, 1.0,
        'Model Artifacts\nmodel · preprocessor · threshold (.joblib)',
        c_ml, 9)

    box(18.0, 5.0, 3.2, 1.4,
        'Groq API\n(Qwen3-32B)', c_external, 12, True)

    # ═══════════════════════════════════════════════════════════════
    #  A R R O W S
    # ═══════════════════════════════════════════════════════════════

    # ── Frontend pages → API endpoints ──────────────────────────
    arrow(5.0, 11.5, 4.5, 10.6, '')                      # frontend box
    arrow(7.1, 11.7, 7.5, 10.6, '')                       # Chat Page → /health area
    arrow(10.2, 11.7, 9.9, 10.6, '')                      # Manual Predict → /predict
    arrow(13.3, 11.7, 12.3, 10.6, '')                     # Dashboard → /chat

    # ── /chat → Session Store ───────────────────────────────────
    arrow(13.0, 10.1, 14.0, 10.1, '')

    # ── /predict → Cache (on hit → return, on miss → predictor) ─
    arrow(9.05, 9.6, 9.2, 8.7, 'cache lookup', label_dy=0.25)

    # ── /chat → Cache ──────────────────────────────────────────
    arrow(11.0, 9.6, 10.2, 8.7, 'cache lookup', label_dy=0.25)

    # ── Cache miss → Intent Router ─────────────────────────────
    arrow(9.4, 7.8, 9.1, 7.0, 'miss', label_dx=-0.45)

    # ── Cache miss (/predict) → Predictor directly ─────────────
    arrow(7.5, 8.1, 4.5, 3.1, 'miss (direct)', label_dx=-0.4, label_dy=0.3)

    # ── Intent Router → Prediction pipeline ────────────────────
    arrow(7.0, 6.3, 4.5, 4.8, 'prediction', label_dx=-0.5)

    # ── Intent Router → Analytics pipeline ─────────────────────
    arrow(11.2, 6.3, 13.5, 4.8, 'analytics', label_dx=0.5)

    # ── Prediction pipeline internal ───────────────────────────
    arrow(2.5, 4.0, 2.5, 3.3, '')            # extractor → predictor
    arrow(2.5, 2.3, 2.5, 1.6, '')            # predictor → formatter
    arrow(4.5, 2.8, 5.5, 2.8, '')            # predictor → feature eng
    arrow(4.5, 2.5, 5.5, 1.3, '')            # predictor → artifacts

    # ── Analytics pipeline internal ────────────────────────────
    arrow(15.5, 4.0, 15.5, 3.3, '')          # SQL agent → SQLite

    # ── LLM connections (dashed) ───────────────────────────────
    dashed_arrow(4.5, 4.5, 18.0, 5.8, 'LLM',
                 label_dx=0.0, label_dy=0.3)               # extractor → Groq
    dashed_arrow(4.5, 1.1, 18.0, 5.2, 'LLM',
                 label_dx=0.0, label_dy=0.3)               # formatter → Groq
    dashed_arrow(11.2, 6.6, 18.0, 6.2, 'LLM',
                 label_dx=0.0, label_dy=0.25)              # intent router → Groq
    dashed_arrow(17.5, 4.5, 18.0, 5.0, 'LLM',
                 label_dx=0.4, label_dy=0.0)               # SQL agent → Groq

    # ═══════════════════════════════════════════════════════════════
    #  L E G E N D  (top-right, well clear of all boxes)
    # ═══════════════════════════════════════════════════════════════
    legend_items = [
        ('Frontend',      c_frontend),
        ('API Layer',     c_api),
        ('Cache',         c_cache),
        ('Chat Pipeline', c_pipeline),
        ('ML Layer',      c_ml),
        ('Data Store',    c_db),
        ('Session',       c_session),
        ('External LLM',  c_external),
    ]
    lx, ly = 18.5, 13.0
    for i, (label, color) in enumerate(legend_items):
        rect = mpatches.FancyBboxPatch(
            (lx, ly - i * 0.48), 0.35, 0.3,
            boxstyle="round,pad=0.05", facecolor=color, edgecolor=border,
        )
        ax.add_patch(rect)
        ax.text(lx + 0.55, ly + 0.15 - i * 0.48, label,
                fontsize=9, va='center')

    # ── save ────────────────────────────────────────────────────────
    from pathlib import Path
    out_path = Path(__file__).resolve().parent / 'architecture_diagram.png'
    plt.savefig(str(out_path), dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f'Saved to {out_path}')


if __name__ == '__main__':
    draw_architecture()
