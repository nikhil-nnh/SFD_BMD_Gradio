# ================================================================
# THREE-SPAN CONTINUOUS BEAM — GRADIO WEB DASHBOARD FOR GOOGLE COLAB
# ================================================================
# Deploy as a Gradio web app (Render-ready); can also be run locally.
# Model: linear elastic Euler-Bernoulli beam, constant EI,
# three equal spans, prescribed vertical support settlements,
# UDL on each span, and linear through-depth thermal gradient.
#
# Sign convention:
#   - UDL q > 0 acts downward
#   - support settlement > 0 is downward
#   - vertical displacement > 0 is upward internally
#   - sagging bending moment is positive
#   - plotted BMD is shown sagging downward (visual convention)
#
# Limitations:
#   - Linear elastic, small-displacement analysis
#   - No axial thermal restraint / uniform temperature effects
#   - No compression-only contact or uplift release
#   - No shear deformation, axial force, or material nonlinearity
# ================================================================


import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gradio as gr
import tempfile, os
from datetime import datetime

# -------------------------- FEM ENGINE ----------------------------

def beam_k(EI, le):
    return EI / le**3 * np.array([
        [12, 6*le, -12, 6*le],
        [6*le, 4*le**2, -6*le, 2*le**2],
        [-12, -6*le, 12, -6*le],
        [6*le, 2*le**2, -6*le, 4*le**2]
    ], dtype=float)

def beam_udl(q, le):
    # q positive downward; v positive upward
    return np.array([
        -q*le/2, -q*le**2/12,
        -q*le/2, q*le**2/12
    ], dtype=float)

def beam_thermal(EI, kappa, le):
    # Equivalent nodal load for constant imposed curvature.
    return EI*kappa*np.array([0, -1, 0, 1], dtype=float)

def analyze_beam(span_m, EI_kNm2, q_ab, q_bc, q_cd,
                 delta_t, alpha, depth_m,
                 s_a_mm, s_b_mm, s_c_mm, s_d_mm,
                 elements_per_span=20, points_per_element=5):

    if span_m <= 0 or EI_kNm2 <= 0 or depth_m <= 0:
        raise ValueError("Span length, EI and beam depth must be positive.")
    if elements_per_span < 4:
        raise ValueError("Use at least 4 elements per span.")

    nspan = 3
    ne = nspan * int(elements_per_span)
    nn = ne + 1
    ndof = 2 * nn
    le = span_m / elements_per_span
    EI = EI_kNm2
    q_by_span = [q_ab, q_bc, q_cd]
    kappa_t = alpha * delta_t / depth_m

    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)
    elem_q = np.zeros(ne)

    for e in range(ne):
        span_index = min(e // elements_per_span, 2)
        q = float(q_by_span[span_index])
        elem_q[e] = q
        dofs = [2*e, 2*e+1, 2*e+2, 2*e+3]
        ke = beam_k(EI, le)
        fe = beam_udl(q, le) + beam_thermal(EI, kappa_t, le)
        K[np.ix_(dofs, dofs)] += ke
        F[dofs] += fe

    # Support nodes at A, B, C, D
    support_nodes = np.array([0, elements_per_span,
                              2*elements_per_span, 3*elements_per_span])
    support_dofs = 2 * support_nodes
    settlements_m = np.array([s_a_mm, s_b_mm, s_c_mm, s_d_mm]) / 1000.0

    # Internal v positive upward; positive settlement is downward.
    prescribed = -settlements_m
    all_dofs = np.arange(ndof)
    free = np.setdiff1d(all_dofs, support_dofs)

    d = np.zeros(ndof)
    d[support_dofs] = prescribed
    Kff = K[np.ix_(free, free)]
    Kfc = K[np.ix_(free, support_dofs)]
    d[free] = np.linalg.solve(Kff, F[free] - Kfc @ prescribed)

    reactions_all = K @ d - F
    reactions = reactions_all[support_dofs]

    # Recover moment from cubic Hermite interpolation.
    # M = EI*(v'' - kappa_T), sagging positive.
    xs, vs, ms = [], [], []
    for e in range(ne):
        dofs = [2*e, 2*e+1, 2*e+2, 2*e+3]
        de = d[dofs]
        q = elem_q[e]
        for j, xi in enumerate(np.linspace(0, 1, points_per_element, endpoint=True)):
            if e > 0 and j == 0:
                continue
            xloc = xi * le
            xglob = e*le + xloc
            N = np.array([
                1 - 3*xi**2 + 2*xi**3,
                le*(xi - 2*xi**2 + xi**3),
                3*xi**2 - 2*xi**3,
                le*(-xi**2 + xi**3)
            ])
            d2N = np.array([
                (-6 + 12*xi)/le**2,
                (-4 + 6*xi)/le,
                (6 - 12*xi)/le**2,
                (-2 + 6*xi)/le
            ])
            v = N @ de
            curvature = d2N @ de
            m = EI * (curvature - kappa_t)
            xs.append(xglob)
            vs.append(v)
            ms.append(m)

    x = np.array(xs)
    v = np.array(vs)
    M = np.array(ms)

    # Recover shear from dM/dx and enforce distributed-load equilibrium
    # elementwise using the left-end section shear from the moment gradient.
    # A dense mesh improves the diagram representation.
    V = np.gradient(M, x, edge_order=2)

    # Better load-aware shear reconstruction: integrate V' = -q for
    # the selected sign convention, anchoring each span to the FE moment
    # field's numerical derivative at its left boundary.
    # Keep numerical derivative as primary recovered shear estimate.
    # Global equilibrium residual:
    total_udl = span_m * (q_ab + q_bc + q_cd)
    total_reaction = float(np.sum(reactions))
    eq_residual = total_reaction - total_udl

    # Reactions include settlement/thermal effects; applied thermal
    # equivalent loads have zero net vertical resultant.
    support_moments = []
    for node in support_nodes:
        idx = int(np.argmin(np.abs(x - node*le)))
        support_moments.append(float(M[idx]))

    results = pd.DataFrame({
        "Position (m)": x,
        "Shear force (kN)": V,
        "Bending moment (kN.m)": M,
        "Deflection (mm)": v * 1000
    })

    support_table = pd.DataFrame({
        "Support": ["A", "B", "C", "D"],
        "Reaction (kN)": reactions,
        "Moment (kN.m)": support_moments,
        "Settlement (mm)": [s_a_mm, s_b_mm, s_c_mm, s_d_mm]
    })

    return {
        "x": x, "v": v, "M": M, "V": V,
        "reactions": reactions,
        "support_moments": np.array(support_moments),
        "support_table": support_table,
        "diagram_table": results,
        "total_udl": total_udl,
        "total_reaction": total_reaction,
        "equilibrium_residual": eq_residual,
        "kappa_t": kappa_t,
        "span": span_m,
        "loads": [q_ab, q_bc, q_cd],
        "settlements": [s_a_mm, s_b_mm, s_c_mm, s_d_mm]
    }

# ----------------------- PLOT CONSTRUCTION ------------------------

def make_beam_loading_plot(r):
    span = r["span"]
    supports_x = np.array([0, span, 2*span, 3*span])
    settlements = np.array(r["settlements"])
    # Exaggerate settlement for visibility only.
    y_support = -settlements / 1000 * 18

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=supports_x, y=y_support, mode="lines",
        line=dict(color="#17365D", width=8),
        name="Beam"
    ))

    for i, lab in enumerate(["A", "B", "C", "D"]):
        fig.add_trace(go.Scatter(
            x=[supports_x[i]], y=[y_support[i]-0.07],
            mode="markers", marker=dict(symbol="triangle-up", size=18,
                                        color="#64748b"),
            showlegend=False, hoverinfo="skip"
        ))
        fig.add_annotation(
            x=supports_x[i], y=y_support[i]-0.32,
            text=f"<b>{lab}</b><br>{settlements[i]:+.1f} mm",
            showarrow=False, font=dict(size=11, color="#334155")
        )

    for i, q in enumerate(r["loads"]):
        xa, xb = supports_x[i], supports_x[i+1]
        y0 = 0.88
        if q > 0:
            fig.add_shape(type="line", x0=xa+0.15, x1=xb-0.15,
                          y0=y0, y1=y0,
                          line=dict(color="#D97706", width=2))
            for xx in np.linspace(xa+0.25, xb-0.25, 13):
                fig.add_annotation(
                    x=xx, y=0.05, ax=xx, ay=y0-0.02,
                    xref="x", yref="y", axref="x", ayref="y",
                    showarrow=True, arrowhead=2, arrowsize=1,
                    arrowwidth=1.5, arrowcolor="#D97706"
                )
            fig.add_annotation(
                x=(xa+xb)/2, y=1.08, text=f"<b>{q:.1f} kN/m</b>",
                showarrow=False, font=dict(size=12, color="#B45309")
            )
        else:
            fig.add_annotation(
                x=(xa+xb)/2, y=0.40, text="No UDL",
                showarrow=False, font=dict(size=10, color="#64748b")
            )
        fig.add_annotation(
            x=(xa+xb)/2, y=-0.80, text=f"{span:.2f} m",
            showarrow=False, font=dict(size=11, color="#334155")
        )
        fig.add_shape(type="line", x0=xa, x1=xb, y0=-0.64, y1=-0.64,
                      line=dict(color="#94A3B8", width=1))

    fig.add_annotation(
        x=0.99, y=1.15, xref="paper", yref="paper",
        text=f"Thermal gradient: ΔT = {r['delta_t']:+.1f} °C (bottom − top)",
        showarrow=False, xanchor="right",
        font=dict(size=11, color="#0F766E")
    )
    fig.update_layout(
        title="BEAM GEOMETRY & APPLIED LOADING",
        height=300, margin=dict(l=25, r=25, t=55, b=25),
        showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(range=[-0.5, 3*span+0.5], visible=False),
        yaxis=dict(range=[-1.2, 1.5], visible=False)
    )
    return fig

def make_sfd_bmd_plot(r):
    x, V, M = r["x"], r["V"], r["M"]
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("SHEAR FORCE DIAGRAM (SFD)",
                        "BENDING MOMENT DIAGRAM (BMD)"),
        horizontal_spacing=0.12
    )
    fig.add_trace(go.Scatter(
        x=x, y=V, mode="lines",
        line=dict(color="#2563EB", width=2.5),
        fill="tozeroy", fillcolor="rgba(37,99,235,0.13)",
        name="SFD",
        hovertemplate="x = %{x:.2f} m<br>V = %{y:.2f} kN<extra></extra>"
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=x, y=-M, mode="lines",
        line=dict(color="#DC2626", width=2.5),
        fill="tozeroy", fillcolor="rgba(220,38,38,0.13)",
        name="BMD",
        customdata=M,
        hovertemplate=("x = %{x:.2f} m<br>"
                       "Physical M = %{customdata:.2f} kN·m<extra></extra>")
    ), row=1, col=2)
    fig.add_hline(y=0, line_color="#111827", line_width=1, row=1, col=1)
    fig.add_hline(y=0, line_color="#111827", line_width=1, row=1, col=2)
    fig.update_xaxes(title_text="Beam length (m)", showgrid=True,
                     gridcolor="#E5E7EB")
    fig.update_yaxes(title_text="Shear force (kN)", showgrid=True,
                     gridcolor="#E5E7EB", row=1, col=1)
    fig.update_yaxes(title_text="Moment (kN·m)", showgrid=True,
                     gridcolor="#E5E7EB", row=1, col=2)
    fig.update_layout(
        height=430, margin=dict(l=45, r=35, t=75, b=45),
        showlegend=False, plot_bgcolor="white", paper_bgcolor="white"
    )
    return fig

def make_deflection_plot(r, amplification):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=r["x"], y=r["v"]*1000*amplification,
        mode="lines", line=dict(color="#7C3AED", width=3),
        name="Deflected shape",
        hovertemplate=("x = %{x:.2f} m<br>"
                       "Amplified displacement = %{y:.3f} mm<extra></extra>")
    ))
    fig.add_hline(y=0, line_color="#111827")
    fig.update_layout(
        title=f"DEFLECTED SHAPE — VISUAL AMPLIFICATION {amplification:.0f}×",
        height=280, margin=dict(l=45, r=25, t=55, b=40),
        xaxis_title="Beam length (m)",
        yaxis_title="Amplified displacement (mm)",
        plot_bgcolor="white", paper_bgcolor="white"
    )
    return fig

# -------------------------- APP CALLBACK --------------------------

def run_dashboard(span_m, EI_kNm2, q_ab, q_bc, q_cd,
                  delta_t, alpha, depth_m,
                  s_a, s_b, s_c, s_d,
                  elements_per_span, amplification):

    r = analyze_beam(
        span_m, EI_kNm2, q_ab, q_bc, q_cd,
        delta_t, alpha, depth_m,
        s_a, s_b, s_c, s_d,
        int(elements_per_span), 5
    )
    r["delta_t"] = delta_t

    max_sag = float(np.max(r["M"]))
    max_hog = float(np.min(r["M"]))
    max_abs_shear = float(np.max(np.abs(r["V"])))
    max_abs_defl = float(np.max(np.abs(r["v"])) * 1000)

    kpis = (
        f"### Live results\n"
        f"| Maximum sagging moment | Maximum hogging moment | "
        f"Maximum absolute shear | Maximum displacement |\n"
        f"|---:|---:|---:|---:|\n"
        f"| **{max_sag:.2f} kN·m** | **{max_hog:.2f} kN·m** | "
        f"**{max_abs_shear:.2f} kN** | **{max_abs_defl:.3f} mm** |"
    )

    support_df = r["support_table"].copy()
    support_df = support_df.round(4)

    status = (
        f"**Analysis checks**  \n"
        f"- Total applied UDL: {r['total_udl']:.3f} kN  \n"
        f"- Sum of vertical reactions: {r['total_reaction']:.3f} kN  \n"
        f"- Vertical equilibrium residual: {r['equilibrium_residual']:.6f} kN  \n"
        f"- Thermal curvature αΔT/h: {r['kappa_t']:.6e} 1/m  \n"
        f"- Mesh: {int(elements_per_span)} elements per span "
        f"({3*int(elements_per_span)} total)  \n"
        f"- Positive settlement is downward; positive UDL is downward."
    )

    beam_fig = make_beam_loading_plot(r)
    diagrams_fig = make_sfd_bmd_plot(r)
    deflection_fig = make_deflection_plot(r, amplification)

    # Create downloadable Excel workbook
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx")
    tmp.close()
    with pd.ExcelWriter(tmp.name, engine="openpyxl") as writer:
        r["diagram_table"].to_excel(writer, sheet_name="SFD_BMD_Deflection",
                                    index=False)
        support_df.to_excel(writer, sheet_name="Support_Results", index=False)
        pd.DataFrame({
            "Parameter": [
                "Span length (m)", "EI (kN.m2)",
                "UDL AB (kN/m)", "UDL BC (kN/m)", "UDL CD (kN/m)",
                "Temperature difference (°C)", "Thermal expansion coefficient (/°C)",
                "Beam depth (m)", "Settlement A (mm)", "Settlement B (mm)",
                "Settlement C (mm)", "Settlement D (mm)",
                "Elements per span", "Deflection amplification"
            ],
            "Value": [
                span_m, EI_kNm2, q_ab, q_bc, q_cd, delta_t, alpha,
                depth_m, s_a, s_b, s_c, s_d,
                int(elements_per_span), amplification
            ]
        }).to_excel(writer, sheet_name="Input_Parameters", index=False)

    return beam_fig, kpis, support_df, diagrams_fig, deflection_fig, status, tmp.name

# ------------------------- GRADIO UI ------------------------------

custom_css = """
.gradio-container {max-width: 1500px !important; margin: auto !important;}
#app-title {text-align:center; margin-bottom:0.2rem;}
#app-subtitle {text-align:center; color:#64748b; margin-bottom:1rem;}
"""

with gr.Blocks(title="Three-Span Beam Analysis", theme=gr.themes.Soft(),
               css=custom_css) as demo:

    gr.Markdown("# Three-Span Continuous Beam Analysis", elem_id="app-title")
    gr.Markdown(
        "Interactive structural analysis dashboard · Live loading · SFD · BMD · Deflection",
        elem_id="app-subtitle"
    )

    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("## Model inputs")
            span = gr.Slider(5, 30, value=10, step=0.5,
                             label="Equal span length (m)")
            EI = gr.Slider(5000, 100000, value=30000, step=1000,
                           label="Flexural rigidity EI (kN·m²)")

            gr.Markdown("### Distributed loading")
            q1 = gr.Slider(0, 100, value=20, step=1, label="UDL on span AB (kN/m)")
            q2 = gr.Slider(0, 100, value=20, step=1, label="UDL on span BC (kN/m)")
            q3 = gr.Slider(0, 100, value=20, step=1, label="UDL on span CD (kN/m)")

            gr.Markdown("### Thermal gradient")
            dT = gr.Slider(-40, 40, value=0, step=1,
                           label="ΔT = bottom − top (°C)")
            alpha = gr.Number(value=12e-6, label="Thermal expansion coefficient (/°C)")
            depth = gr.Slider(0.2, 3.0, value=1.0, step=0.05,
                              label="Beam depth (m)")

            gr.Markdown("### Support settlements")
            sA = gr.Slider(-20, 20, value=0, step=0.5, label="A settlement (mm)")
            sB = gr.Slider(-20, 20, value=0, step=0.5, label="B settlement (mm)")
            sC = gr.Slider(-20, 20, value=0, step=0.5, label="C settlement (mm)")
            sD = gr.Slider(-20, 20, value=0, step=0.5, label="D settlement (mm)")

            gr.Markdown("### Analysis display")
            mesh = gr.Slider(4, 40, value=20, step=2,
                             label="Finite elements per span")
            amp = gr.Slider(1, 1000, value=100, step=10,
                            label="Deflection visual amplification")

            run_btn = gr.Button("Run / Update Analysis", variant="primary")
            gr.Markdown(
                "*Tip: Change inputs and press Run / Update Analysis. "
                "The dashboard refreshes all plots and results together.*"
            )

        with gr.Column(scale=3, min_width=600):
            beam_plot = gr.Plot(label="Beam geometry and applied loading")
            kpi_md = gr.Markdown()
            support_table = gr.Dataframe(
                label="Support reactions and support moments",
                interactive=False
            )
            diagrams_plot = gr.Plot(label="SFD and BMD — side by side")
            deflection_plot = gr.Plot(label="Deflected shape")
            status_md = gr.Markdown()
            download_file = gr.File(label="Download complete Excel results")

    inputs = [span, EI, q1, q2, q3, dT, alpha, depth,
              sA, sB, sC, sD, mesh, amp]
    outputs = [beam_plot, kpi_md, support_table,
               diagrams_plot, deflection_plot, status_md, download_file]

    # Recalculate automatically when a control is changed.
    # The button is also retained for an explicit manual refresh.
    for component in inputs:
        component.change(fn=run_dashboard, inputs=inputs, outputs=outputs)

    run_btn.click(fn=run_dashboard, inputs=inputs, outputs=outputs)

    # Initial render on page load
    demo.load(fn=run_dashboard, inputs=inputs, outputs=outputs)

demo.queue()
# Render requires the app to listen on 0.0.0.0 and its assigned PORT.
# Locally, PORT defaults to 10000; Render supplies PORT automatically.
render_port = int(os.environ.get("PORT", "10000"))
demo.launch(
    server_name="0.0.0.0",
    server_port=render_port,
    share=False,
    debug=False,
    show_error=True
)
