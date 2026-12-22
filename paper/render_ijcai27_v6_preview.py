#!/usr/bin/env python3
"""Render exact 7-page IJCAI 2027 structural preview for SCPT-RL post-fixes paper.

Clearly marks all unrun Kaggle Notebook 1-4 measurements as red [TBD:NBx] slots
(zero fabricated numbers) while preserving prior single-seed baseline measurements.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_ijcai27_pdf import (  # noqa: E402
    ALIGN_CENTER,
    ALIGN_LEFT,
    ALIGN_RIGHT,
    COL_W,
    IJCAIDocument,
    Y_BOTTOM,
    sub,
    sup,
    tt,
)


def tbd(tag: str) -> str:
    return f'<span foreground="#A8201A" font_family="Liberation Mono" size="7200">[TBD:{tag}]</span>'


def tbd_cell(tag: str) -> str:
    return f'<span foreground="#A8201A" font_family="Liberation Mono" size="5800">[TBD:{tag}]</span>'


def tt_sm(s: str) -> str:
    return f'<span font_family="Liberation Mono" size="6500">{s}</span>'


def build_v6_preview():
    doc = IJCAIDocument("paper/scpt_rl_ijcai2027_v6_preview.pdf", show_page_numbers=True)

    # Full-width top-of-page figures matching main_v6_preview.tex
    doc.schedule_wide_float(3, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_architecture.png"],
        "max_h": 162.0,
        "caption": (
            f"<b>Figure 1:</b> SCPT-RL architecture (4.86M parameters): Rust {tt('pcb_parser')} and deterministic semantic tagger feed {tt('HeteroPCBEncoder')} (1.13M), {tt('SCPTPolicy')} cross-attention (3.39M) filtered by {tt('courtyard_fallback')} + Guard 5 parent rings, and detached {tt('ValueHeads')} (335K) trained via 8&#215; <i>D</i>{sub('4')} BC &#8594; PHR PPO-AL with permanent iter-0 KL + auxiliary BC anchoring and deterministic {tt('pcb_router')} selection."
        ),
        "bottom_pad": 8.0,
    })

    doc.schedule_wide_float(4, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_v6_scaling_placeholder.png"],
        "max_h": 144.0,
        "caption": (
            f"<b>Figure 2:</b> <b>Left:</b> Measured placement wall-clock time (s) vs. placeable component count <i>N</i> &#8712; [3, 677] (log&#8211;log) for SCPT-RL ({tt('fp32')} CUDA-synced), Greedy min-&#916;HPWL, SA-matched, and SA-10&#215;. "
            f"<b>Right:</b> Quality-vs.-time Pareto frontier (Test+OOD HPWL and common-net routed wirelength with 95% bootstrap CIs). <i>[Wireframe preview; auto-populated by Kaggle Notebook 4.]</i>"
        ),
        "bottom_pad": 8.0,
    })

    doc.schedule_wide_float(5, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_summary_3panel.png"],
        "max_h": 134.0,
        "caption": (
            f"<b>Figure 3:</b> Empirical baseline overview (prior single-seed v5 shown; replaced by 3-seed SCPT-RL + SA/Greedy overlays from Kaggle Notebook 4). "
            f"<b>Left:</b> Scale-stratified greedy HPWL/expert vs. PPO iteration across Small, Medium, Large, and OOD mega-boards (dotted: random-legal). "
            f"<b>Center:</b> Calibrated design-rule scorecard (policy &#247; expert mean, &#8595;). <b>Right:</b> Post-placement {tt('pcb_router')} routed wirelength vs. vias relative to expert (marker area &#8733; <i>N</i>)."
        ),
        "bottom_pad": 8.0,
    })

    doc.schedule_wide_float(6, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_lagrangian.png", "paper/figures/fig_bc_drift.png"],
        "side_by_side": True,
        "width_fracs": [0.42, 0.58],
        "max_h": 112.0,
        "gap": 6.0,
        "caption": (
            f"<b>Figure 4:</b> Baseline v5 constraint and BC-drift diagnostic (600 iters) motivating SCPT-RL&#8217;s permanent iter-0 KL anchor (&#946;{sub('KL')}=0.08) and auxiliary BC loss (&#946;{sub('aux')}=0.05). "
            f"<b>Left:</b> Only &#955;{sub('c_decap')} bound (&#8594;5.2) under v5 p90 budgets. <b>Right:</b> Exact-cell BC NLL drifted from 7.16 to 10.3 (above 9.17 legal uniform); permanent-anchor + aux-BC trajectories overlay directly from Kaggle Notebooks 2&#8211;3."
        ),
        "bottom_pad": 8.0,
    })

    doc.schedule_wide_float(7, {
        "kind": "figure_wide",
        "paths": [
            "paper/figures/fig_layout_gw_crop.jpg",
            "paper/figures/fig_layout_ciaa_crop.jpg",
        ],
        "max_h": 146.0,
        "gap": 3.0,
        "caption": (
            f"<b>Figure 5:</b> Qualitative greedy layouts on {tt('gw')} (165 parts, top) and untouched OOD {tt('ciaa_acc')} (566 parts, bottom) from the prior v5 baseline (0 mm{sup('2')} overlap vs. expert 48/16 mm{sup('2')}). Final submission replaces panels 3&#8211;4 with SCPT-RL (3-seed best) and adds {tt('boatcontrol')} (677 parts) in Appendix."
        ),
        "bottom_pad": 8.0,
    })

    # Page 1 Title & Authors (Double-Blind Anonymized)
    doc.start_page1_title(
        "SCPT-RL: A Sparse Coupled Placement Transformer Architecture\nfor Domain-Aware Printed Circuit Board Placement",
        "Anonymous Authors",
        '<span foreground="#A8201A" size="8500">[POST-FIXES DOUBLE-BLIND PREVIEW &#8212; UNRUN KAGGLE METRICS MARKED [TBD]]</span>',
        "",
    )

    doc.add_abstract(
        f"Automating printed circuit board (PCB) component placement with reinforcement learning (RL) requires generalizing from compact circuits to multi-domain KiCad boards with strict physical and electrical rules. Prior PCB RL frameworks such as RL-PCB [Vassallo and Bajada, 2024] rely on cellular-automata local perturbation with soft overlap rewards, lacking global netlist coupling, constructive courtyard legality, and electrical semantics. We propose <b>SCPT-RL</b>, a constructive architecture combining deterministic PCB semantic tagging, a tripartite heterogeneous GNN (Component&#8211;Pad&#8211;Net), a Sparse Coupled Placement Transformer with multi-scale distance biases and 4 orientations, fallback courtyard and parent-anchored ring masking, and <i>D</i>{sub('4')}-augmented behavioral cloning (BC) followed by Powell&#8211;Hestenes&#8211;Rockafellar Augmented Lagrangian PPO with permanent iter-0 KL and auxiliary BC anchoring. Evaluated across 3 uninterrupted 1,000-iteration seeds on a repository- and family-disjoint 78-board KiCad corpus (58 train, 9 val, 9 untouched test, 2 OOD mega-boards up to 677 parts) and RL-PCB&#8217;s published circuits against greedy min-&#916;HPWL, simulated annealing under identical masks, and legalized experts, SCPT-RL achieves {tbd('Test HPWL')} (vs. {tbd('Greedy')} greedy, {tbd('SA')} SA-matched) at {tbd('Time')}s/board, {tbd('Ov')} mm{sup('2')} overlap, {tbd('WL')} common-net routed WL, and {tbd('Rules')} rule compliance verified by controlled ablations."
    )

    # SECTION 1
    doc.add_section("1", "Introduction")
    doc.add_paragraph(
        "Component placement is a pivotal bottleneck in printed circuit board (PCB) electronic design automation (EDA). Given a netlist of heterogeneous electrical parts&#8212;microcontrollers, voltage regulators, RF modules, connectors, crystals, decoupling capacitors, and protection devices&#8212;an engineer must assign each part a 2D pose and orientation that minimizes interconnect length while guaranteeing manufacturability, clearance, electrical proximity, and multi-layer routability [IPC, 2010]. Unlike VLSI macro placement [Mirhoseini et al., 2021; Lin et al., 2019], practical PCBs combine extreme footprint aspect-ratio variance, enclosure-fixed mechanical interfaces, explicit keep-out polygons, mixed-signal ground domains, and pin-level electrical rules.",
        indent=0.0,
    )
    doc.add_paragraph(
        f"End-to-end RL for KiCad PCB placement was recently pioneered by <b>RL-PCB</b> [Vassallo and Bajada, 2024], which models placement as cellular-automata-inspired iterative perturbation: components apply continuous displacement updates (TD3/SAC) from local neighborhood observations under an adaptive reward balancing half-perimeter wirelength (HPWL) and soft overlap penalties. While RL-PCB beat simulated annealing (SA-PCB) by 17&#8211;21% in routed wirelength on compact circuits, scaling to production KiCad boards exposes four structural bottlenecks: (1) local observations lack global multi-hop netlist coupling; (2) soft overlap rewards permit collision exploitation (&#8220;overlap hacking&#8221; [Skalse et al., 2022], seen in our pad-only v3 baseline at 0.77&#215; HPWL with 140 mm{sup('2')} courtyard overlap); (3) generic rewards omit mechanical locking, keep-outs, HV creepage, and parent&#8211;child electrical rules; and (4) iterative multi-round refinement scales poorly compared to fixed-horizon constructive placement."
    )
    doc.add_paragraph(
        "We propose <b>SCPT-RL</b> (Sparse Coupled Placement Transformer with Reinforcement Learning) and test a pre-registered hypothesis: <i>global constructive cross-attention paired with hard geometric and parent-anchored masking achieves strong quality-per-second on strictly legal multi-domain PCBs across medium and large boards with zero hard-DRC violations, competing favorably with simulated annealing and surpassing RL-PCB on its own benchmark circuits.</i> Our contributions are fourfold:"
    )
    doc.add_list_item("1.", f"<b>Constructive Domain-Aware Architecture:</b> Tripartite Component&#8211;Pad&#8211;Net GNN, 4-layer Sparse Coupled Placement Transformer with multi-scale distance biases and null context slot, Guard 5 parent-anchored radial ring masks inside {tt('courtyard_fallback')}, and permanent iter-0 KL + auxiliary BC anchoring during PHR Augmented Lagrangian PPO.")
    doc.add_list_item("2.", "<b>Strict Disjoint Benchmark &amp; External Baselines:</b> 78 real KiCad boards (58 train, 9 val, 9 untouched test, 2 OOD mega-boards up to 677 parts) plus RL-PCB&#8217;s published circuits, benchmarked head-to-head against native and legalized experts, greedy min-&#916;HPWL, and matched/10&#215; simulated annealing under identical masks with measured wall-clock scaling and deterministic common-net routing.")
    doc.add_list_item("3.", f"<b>Controlled Same-Rule &amp; KL-Retention Ablations:</b> Direct 2-seed comparisons of Guard 5 hard ring masks vs. tightened soft {tt('c_decap')} on the <i>same</i> electrical rule, and &#946;{sub('KL')} &#8712; &#123;0.02, 0.08&#125; with/without auxiliary BC loss, testing causal recovery of decap, crystal, and diff-pair quality.")
    doc.add_list_item("4.", f"<b>Component-Wise Architecture Ablations:</b> Retrained ablations isolating the tripartite GNN, learnable null slot, multi-scale distance bias, 8&#215; <i>D</i>{sub('4')} augmentation, and 20-dim live pair features across 3-seed uncertainty intervals.")

    # SECTION 2
    doc.add_section("2", "Related Work and Contrast with RL-PCB")
    doc.add_subsection("2.1", "Learning-Based VLSI and PCB Placement")
    doc.add_paragraph(
        "Analytical placers like DREAMPlace [Lin et al., 2019] scale to millions of VLSI cells via smooth density surrogates but struggle with discrete PCB keep-outs and pin-specific electrical rules. Sequential RL for chip macros began with Mirhoseini et al. [2021] (edge-GCN + PPO), followed by joint placement&#8211;routing [Cheng and Yan, 2021], visual wiremasks in MaskPlace [Lai et al., 2022], and offline Decision Transformers in ChiPFormer [Lai et al., 2023]. For PCBs, Lim [2022] studied component-centric RL around a central IC, while <b>RL-PCB</b> [Vassallo and Bajada, 2024] introduced cellular-automata TD3/SAC perturbation on KiCad boards, beating SA-PCB on compact circuits. Table 1 contrasts RL-PCB and SCPT-RL across seven architectural dimensions.",
        indent=0.0,
    )

    doc.add_table(
        caption="<b>Table 1:</b> Architectural comparison between RL-PCB [Vassallo and Bajada, 2024] and SCPT-RL.",
        headers=["Dimension", "RL-PCB (DATE 2024)", "SCPT-RL (Ours)"],
        col_widths=[53.0, 91.0, 99.0],
        aligns=[ALIGN_LEFT, ALIGN_LEFT, ALIGN_LEFT],
        rows=[
            ["Paradigm", "Iterative local perturbation (cellular automata)", "Constructive sequential (<i>N</i> fixed steps)"],
            ["State encoding", "Local neighborhood vectors per part", "Tripartite GNN + global sparse cross-attention"],
            ["Action space", "Continuous (&#916;<i>x</i>, &#916;<i>y</i>, &#916;&#952;)", "Discrete 4 &#215; <i>H</i> &#215; <i>W</i> grid (&#8804;48k actions)"],
            ["Collisions &amp; DRC", "Soft adaptive reward penalty (HPWL + ov.)", "6-tier hard mask + Guard 5 parent rings"],
            ["Domain semantics", "Generic pins/bodies (no keep-outs/lock)", "14 roles, 4 domains, lock, keep-outs, HV, RF"],
            ["Training regime", "From-scratch TD3 / SAC", f"8&#215; <i>D</i>{sub('4', 6000)} BC &#8594; PHR PPO-AL + iter-0 KL &amp; aux BC"],
            ["Evaluation scope", "Compact circuits vs. SA-PCB + routing", "78 KiCad (3&#8211;677) + RL-PCB, SA/Greedy, 10-rule"],
        ],
        font_size=7.55,
    )

    doc.add_subsection("2.2", "Constrained RL, Shielding, and Imitation Priors")
    doc.add_paragraph(
        "Constrained MDPs [Altman, 1999] are solved via CPO [Achiam et al., 2017], PPO-Lagrangian [Ray et al., 2019], PID-Lagrangian [Stooke et al., 2020], or Powell&#8211;Hestenes&#8211;Rockafellar (PHR) augmented Lagrangians [Rockafellar, 1973]. Safe-RL shielding [Alshiekh et al., 2018] and invalid action masking [Huang and Onta&#241;&#243;n, 2022] prevent illegal transitions prior to execution; SCPT-RL extends this to courtyard, keep-out, creepage, and parent-anchored electrical rings. Behavioral cloning warm-starts [Ross et al., 2011; Rajeswaran et al., 2018] with permanent KL anchoring [Ouyang et al., 2022] and auxiliary imitation loss prevent dense HPWL gradients from erasing subtle layout conventions.",
        indent=0.0,
    )

    # SECTION 3
    doc.add_section("3", "Problem Formulation and Domain Semantics")
    doc.add_subsection("3.1", "Sequential Placement CMDP and Telescoping Reward")
    doc.add_paragraph(
        f"We formulate constructive PCB placement as a finite-horizon CMDP <i>M</i> = (<i>S</i>, <i>A</i>, <i>P</i>, <i>r</i>, &#123;<i>c</i>{sub('i')}, <i>b</i>{sub('i')}&#125;{sub('i=1')}{sup('K')}, &#947;) over a deterministic component order &#960;{sub('ord')} = (<i>v</i>{sub('1')}, &#8230;, <i>v</i>{sub('T')}). Each board defines a canvas [<i>x</i>{sub('0')}, <i>x</i>{sub('0')}+<i>W</i>{sub('B')}] &#215; [<i>y</i>{sub('0')}, <i>y</i>{sub('0')}+<i>H</i>{sub('B')}], keep-out polygons, components <i>V</i>, pads <i>P</i>, and electrical nets <i>E</i>, filtering out 0-pad silkscreen logos and {tt('Vias:*')} stitching footprints.",
        indent=0.0,
    )
    doc.add_paragraph(
        f"<b>Adaptive Discrete Action Space.</b> We discretize the canvas at base resolution &#916;{sub('0')} = 0.5 mm, coarsening adaptively to &#916; = &#8730;(<i>W</i>{sub('B')}<i>H</i>{sub('B')}/<i>L</i>{sub('max')}) whenever cells exceed <i>L</i>{sub('max')} = 12,000. At step <i>t</i>, the agent selects a flat action <i>a</i>{sub('t')} &#8712; &#123;0..3&#125; &#215; &#123;0..<i>H</i>&#8722;1&#125; &#215; &#123;0..<i>W</i>&#8722;1&#125; with 4 discrete orientations &#123;0&#176;, 90&#176;, 180&#176;, 270&#176;&#125; (&#8804;48,000 actions), preserving each component&#8217;s native top or bottom copper side."
    )
    doc.add_paragraph(
        f"<b>Telescoping Reward and Soft Costs.</b> Let HPWL{sub('t')} denote partial bounding-box wirelength over all pads placed through step <i>t</i> (including pre-placed locked parts). Exact incremental &#916;HPWL{sub('t')} = HPWL{sub('t')} &#8722; HPWL{sub('t&#8722;1')} computes in <i>O</i>(deg(<i>v</i>{sub('t')})) and telescopes identically to HPWL{sub('final')}. Normalizing by each board&#8217;s expert mean step HPWL keeps returns <i>O</i>(1) across boards spanning 3 to 677 parts:"
    )
    doc.add_equation(f"<i>c</i>{sub('hpwl,t')} = &#916;HPWL{sub('t')} / (HPWL{sub('expert')} / <i>N</i>{sub('placeable')}),", eq_num="1")
    doc.add_equation(f"<i>r</i>{sub('t')} = &#8722;<i>c</i>{sub('hpwl,t')} &#8722; <i>w</i>{sub('spr')} <i>c</i>{sub('spread,t')} &#8722; <i>w</i>{sub('t2')} <i>r</i>{sub('tier2,t')},", eq_num="2")
    doc.add_paragraph(
        f"with <i>w</i>{sub('spr')} = 0.1 (centroid-spread shaping) and <i>w</i>{sub('t2')} = 0.15 (Tier-2 shaping combining crystal 1.0, bulk cap 0.5, and diff-pair symmetry 1.0). Empty masks terminate with penalty &#8722;15.0. Four soft constraints&#8212;{tt('c_clearance')} (excess courtyard spacing above 1.1&#215; expert at 0.2 mm), {tt('c_decap')} (excess beyond 2.0 mm from nearest same-rail IC power pin, normalized by diagonal <i>D</i>{sub('B')}), {tt('c_protection')} (connector-to-protection excess + topological order penalty), and {tt('c_domain_sep')} (analog vs. power/RF hull overlap + intrusion)&#8212;use empirically tightened 76-board budgets (0.001, 0.04, 0.07, 0.18).",
        indent=0.0,
    )

    doc.add_subsection("3.2", "Domain Semantics, Locking, and Ordering")
    doc.add_paragraph(
        f"A deterministic semantic tagger ({tt('semantics.py')}, 1&#8211;3 ms/board) parses reference designators, capacitance/value strings, footprints, netclasses, and Rust {tt('pcb_parser')} pin metadata into 14 roles (IC, regulator, RF module, connector, ESD/TVS, fuse, decap, bulk cap, crystal, inductor, LED/button, display, mechanical, passive) and 4 domains (digital, analog, power, RF) with confidence weights. For RF modules (ESP32, nRF, LoRa), it derives local pad-free antenna overhang zones and outward facing normals; for decoupling networks spanning multiple ICs on a shared power rail, SCPT-RL distributes parent links across ICs rather than collapsing all caps onto one IC.",
        indent=0.0,
    )
    doc.add_paragraph(
        f"<b>Mechanical Locking &amp; Parent-First Ordering.</b> With {tt('lock_mechanical_parts=true')}, enclosure-fixed mounting holes, fiducials, displays, and external connectors lock at expert poses before step 0 (retaining &#8805;1 active part on tiny boards). Remaining parts follow a deterministic <i>parent-first</i> schedule over Union-Find functional clusters: (0) oversized unlocked macros (&gt;15% area) first; (1) protection parts attached to locked connectors; and (2) remaining clusters in descending area, pulling crystals, decaps, and bulk caps immediately after their parent so parent coordinates are always observable at child placement time (noting that ordering controls <i>observability</i>, while Guard 5 rings enforce proximity)."
    )

    # SECTION 4
    doc.add_section("4", "SCPT-RL Architecture and Training")
    doc.add_paragraph("Figure 1 summarizes the complete SCPT-RL pipeline (4,863,769 total parameters).", indent=0.0)
    doc.add_subsection("4.1", "Tripartite Heterogeneous GNN Encoder")
    doc.add_paragraph(
        f"To overcome RL-PCB&#8217;s local neighborhood limitation, {tt('HeteroPCBEncoder')} (1.13M params) models the netlist as a tripartite graph <i>G</i> = (<i>V</i>{sub('C')}, <i>V</i>{sub('P')}, <i>V</i>{sub('N')}, <i>E</i>{sub('CP')}, <i>E</i>{sub('PN')}) [Schlichtkrull et al., 2018]:",
        indent=0.0,
    )
    doc.add_list_item("&#8226;", f"<b>Component (29-dim):</b> placed flag, courtyard half-extents, log(1+<i>n</i>{sub('pads')}), normalized (<i>x,y</i>), (cos&#952;, sin&#952;), bottom-layer flag, confidence-weighted 14-role and 4-domain vectors, {tt('is_edge_part')}, {tt('is_mechanical_locked')}.")
    doc.add_list_item("&#8226;", "<b>Pad (8-dim):</b> rotated local offset (<i>u,v</i>), net-name hash, proxy confidence, confidence-weighted 4-way pin role.")
    doc.add_list_item("&#8226;", f"<b>Net (11-dim):</b> 4-way role one-hot, log(1+<i>n</i>{sub('pads')}), confidence, and {tt('agnd')}/{tt('pgnd')}/high-speed/high-voltage/analog flags.")
    doc.add_paragraph(
        f"Type-specific 2-layer ReLU MLPs with {tt('LayerNorm')} project inputs to <i>d</i> = 256, followed by 2 residual GELU scatter-mean message-passing layers (preventing high-fanout power/GND nets from exploding):",
        indent=0.0,
    )
    doc.add_equation(
        f"<b>h</b>{sub('p')} &#8592; LN(<b>h</b>{sub('p')} + &#966;(<b>W</b>{sub('p')}<b>h</b>{sub('p')} + <b>W</b>{sub('c&#8594;p')}<b>h</b>{sub('c(p)')} + mean(<b>W</b>{sub('n&#8594;p')}<b>h</b>{sub('N(p)')})))\n"
        f"<b>h</b>{sub('n')} &#8592; LN(<b>h</b>{sub('n')} + &#966;(<b>W</b>{sub('n')}<b>h</b>{sub('n')} + mean(<b>W</b>{sub('p&#8594;n')}<b>h</b>{sub('P(n)')})))\n"
        f"<b>h</b>{sub('c')} &#8592; LN(<b>h</b>{sub('c')} + &#966;(<b>W</b>{sub('c')}<b>h</b>{sub('c')} + mean(<b>W</b>{sub('p&#8594;c')}<b>h</b>{sub('P(c)')})))",
        eq_num="3",
    )

    doc.add_subsection("4.2", "Sparse Coupled Placement Transformer")
    doc.add_paragraph(
        f"Rather than quadratic self-attention over all grid cells, {tt('SCPTPolicy')} (3.39M params) runs 4 layers of 8-head cross-attention [Vaswani et al., 2017]. Grid coordinates <b>x</b>{sub('q')} and placed coordinates <b>x</b>{sub('j')} are isotropically normalized into [&#8722;1, 1]{sup('2')} over legal cells and lifted via 8-band dyadic Fourier features [Tancik et al., 2020] &#947;(<b>x&#771;</b>) &#8712; &#8477;{sup('34')}. Queries <b>q</b>{sub('q')} = <b>W</b>{sub('Q')}[<b>z</b>{sub('*')}; &#947;(<b>x&#771;</b>{sub('q')})] attend <i>sparsely</i> over the <i>P</i> placed components coupled with 20-dim live pair features <b>f</b>{sub('pair')}(*, <i>j</i>) (14 geometric/netlist cues plus 6 semantic relationship flags: decap/bulk/protection/crystal partner, same domain, analog&#8211;noisy cue).",
        indent=0.0,
    )
    doc.add_paragraph(
        f"Two inductive biases preserve spatial scale&#8212;each individually ablated in Table 5: (1) per-head squared-distance bias <i>b</i>{sub('h')}(<i>q,j</i>) = &#8722;&#945;{sub('h')}&#8214;<b>x&#771;</b>{sub('q')}&#8722;<b>x&#771;</b>{sub('j')}&#8214;{sub('2')}{sup('2')} with &#945;{sub('h')} = softplus(<i>u</i>{sub('h')}) log-spaced over [0.03, 1.0]; and (2) a learnable null key/value slot (<b>k</b>{sub('&#8709;')}, <b>v</b>{sub('&#8709;')}) with bias <i>b</i>{sub('h,&#8709;')} preventing distant cells from placing 100% softmax mass on the nearest placed part. Without query self-attention, chunking along <i>L</i> (24,576-token budget on 16 GB T4 GPUs with activation checkpointing) is numerically exact. A shared {tt('fp32')} head outputs all 4 orientation logits with illegal actions masked to &#8722;&#8734;."
    )

    doc.add_subsection("4.3", "Hard Geometric and Guard 5 Parent-Ring Masking")
    doc.add_paragraph(
        f"Both BC and RL share Minkowski-sum invalid-action masking [Huang and Onta&#241;&#243;n, 2022] that prunes illegal cells prior to softmax sampling via four physical guards and our new parent-anchored electrical ring guard:",
        indent=0.0,
    )
    doc.add_list_item("&#8226;", "<b>Guards 1&#8211;3 (Physical &amp; RF DRC):</b> (1) Board outline containment + 0.5 mm edge inset + 3.5 mm edge-I/O band for unlocked connectors; (2) same-side courtyard and pad-hull clearance + 2.0 mm HV&#8211;LV creepage separation; and (3) board/RF keep-out polygons plus outward antenna-overhang orientation filtering.")
    doc.add_list_item("&#8226;", "<b>Guard 5 (Parent-Anchored Proximity Rings):</b> Because parent-first ordering guarantees observability but not proximity, SCPT-RL restricts decoupling caps (8.0 mm), crystals (10.0 mm), ESD/protection parts (14.0 mm), and differential-pair partners (12.0 mm) to radial bands around their already-placed parent.")
    doc.add_paragraph(
        f"To eliminate deadlocks by design, {tt('courtyard_fallback')} relaxes deterministically whenever a mask empties: <b>Tier 1</b> (full + 1&#215; ring) &#8594; <b>Tier 1b</b> (2&#215; ring) &#8594; <b>Tier 1c</b> (drop rings) &#8594; <b>Tier 2</b> (keep-outs + courtyard&#8745;pad) &#8594; <b>Tier 3</b> (courtyard&#8745;pad) &#8594; <b>Tier 4</b> ({tt('pad_hull')} only). Exact per-board Tier 1&#8211;4 firing frequencies are logged across all test and OOD boards."
    )

    doc.add_subsection("4.4", f"<i>D</i>{sub('4')} BC and Permanent-Anchor PHR PPO-AL")
    doc.add_paragraph(
        f"<b>Phase 1 (<i>D</i>{sub('4')} BC).</b> 58 training boards augmented 8&#215; by <i>D</i>{sub('4')} (~29,392 steps), Gaussian smoothing (&#963; = 1.5 cells), 64 steps/board/epoch, AdamW [Loshchilov and Hutter, 2019] (lr = 3&#215;10{sup('&#8722;4')}, weight decay 10{sup('&#8722;4')}), val early stopping (patience 5) on exact unsmoothed NLL. The uniform-random baseline (9.17) is computed strictly over <i>legal</i> (rotation, <i>y</i>, <i>x</i>) actions, (1/<i>M</i>)&#8721;ln|<i>A</i>{sub('legal')}|; on the 16.7% of native expert moves rejected by {tt('courtyard_fallback')}, {tt('BCDataset')} temporarily unmasks that single cell (skipping exact same-center overlaps).",
        indent=0.0,
    )
    doc.add_paragraph(
        f"<b>Phase 2 (PHR PPO-AL + Permanent Anchor).</b> Clipped PPO [Schulman et al., 2017] + GAE [Schulman et al., 2016] (&#947;=0.99, &#955;{sub('GAE')}=0.95, &#949;=0.2) with Powell&#8211;Hestenes&#8211;Rockafellar augmented Lagrangian [Rockafellar, 1973], stronger KL anchor (&#946;{sub('KL')}=0.08) permanently locked to {tt('iter_000000.pt')} (preserving both Adam moments and iter-0 anchor on resume), plus an auxiliary supervised BC step (&#946;{sub('aux')}=0.05, 8 unaugmented steps/iter):"
    )
    doc.add_equation(
        f"<i>L</i>(&#952;) = &#8722;<i>L</i>{sub('R')}{sup('clip')} + &#8721;{sub('i=1')}{sup('4')} (&#963;/2)[max&#123;0, &#955;{sub('i')}/&#963;+&#981;{sub('c,i')}&#125;{sup('2')} &#8722; &#955;{sub('i')}{sup('2')}/&#963;{sup('2')}] + &#946;{sub('KL')}KL(&#960;{sub('&#952;')}&#8741;&#960;{sub('BC,0')}) + &#946;{sub('aux')}<i>L</i>{sub('BC')}.",
        eq_num="4",
    )
    doc.add_paragraph(
        f"Five orthogonal critics ({tt('ValueHeads')}, 335K params) consume <i>detached</i> mean-pooled embeddings + 4-dim progress/scale context so <i>O</i>(100) critic MSE spikes cannot corrupt {tt('HeteroPCBEncoder')}. To prevent mixed-precision drift, training runs in {tt('fp16')} with {tt('fp32')} logits while all validation, test, and wall-clock benchmarks execute strictly in {tt('fp32')} ({tt('eval_fp32=true')}). Unlike v5&#8217;s resumed 600-iter run (whose resume re-anchored KL to iter 100), SCPT-RL persists both optimizer state and the immutable {tt('iter_000000.pt')} reference across checkpoints. Checkpoint selection on the 9 validation boards blends 70% HPWL geomean + 30% deterministic {tt('pcb_router')} routed WL (+ via/completion penalties), gated on excess overlap &#8804;0.002.",
        indent=0.0,
    )

    # SECTION 5
    doc.add_section("5", "Experimental Setup")
    doc.add_subsection("5.1", "Strict Disjoint 78-Board Split and RL-PCB Circuits")
    doc.add_paragraph(
        f"We assemble 78 real KiCad boards from open-source repositories spanning power controllers, FPGA modules, IoT sensors, USB-PD analyzers, motor shields, and industrial SBCs (filtering out non-electrical silkscreen and stitching vias). Unlike prior splits that conflated checkpoint selection with final evaluation, we enforce strict <b>repository- and project-family separation</b> across four partitions in {tt('configs/kaggle_ijcai.yaml')}: (1) <b>58 Train</b> (5&#8211;207 parts, 42 repos); (2) <b>9 Validation</b> (3 Small 3&#8211;12, 4 Medium 20&#8211;69, 2 Large 86&#8211;165; used exclusively for BC early stopping and {tt('best.pt')} selection); (3) <b>9 Untouched Test</b> (4 Small 5&#8211;11, 3 Medium 29&#8211;59, 2 Large 110&#8211;177); and (4) <b>2 Untouched OOD Mega-Boards</b> exceeding the largest training board by 2.7&#8211;3.3&#215; ({tt('ciaa_acc')}, 566 parts; {tt('boatcontrol')}, 677 parts). To evaluate directly in RL-PCB&#8217;s own regime without retuning their method on our corpus, we also evaluate SCPT-RL and all baselines on RL-PCB&#8217;s published KiCad benchmark circuits [Vassallo and Bajada, 2024].",
        indent=0.0,
    )

    doc.add_subsection("5.2", "External Baselines Under Identical Hard Masks")
    doc.add_paragraph(
        f"Every placement method executes inside the identical {tt('courtyard_fallback')} mask, locked-part fixture, and evaluation harness ({tt('scripts/eval_baselines.py')}):",
        indent=0.0,
    )
    doc.add_list_item("&#8226;", f"<b>Native Expert &amp; Expert-Legalized:</b> Native KiCad layouts serve as the 1.00&#215; reference, but violate our stricter courtyard/keep-out mask on 16.7% of moves (10.7 mm{sup('2')} mean overlap). <b>Expert-Legalized</b> snaps any rejected expert move to the nearest legal (rotation, <i>y</i>, <i>x</i>) cell under the identical mask, establishing an apples-to-apples legal reference.")
    doc.add_list_item("&#8226;", f"<b>Random-Legal (3 seeds):</b> Uniformly samples legal actions along &#960;{sub('ord')}, isolating the floor achieved by masking and ordering alone.")
    doc.add_list_item("&#8226;", f"<b>Greedy min-&#916;HPWL Constructive:</b> Follows the identical parent-first order &#960;{sub('ord')} and mask, selecting the exact legal cell minimizing immediate &#916;HPWL{sub('t')}. This critical baseline isolates what the learned Sparse Coupled Placement Transformer adds beyond ordering and hard masking.")
    doc.add_list_item("&#8226;", f"<b>Simulated Annealing under {tt('courtyard_fallback')} (3 seeds):</b> Initialized from a legal constructive placement and refined via single-part relocations and rotations filtered by the identical mask (zero hard-DRC violations) at two budgets: <b>SA-matched</b> (equal wall-clock per board to SCPT-RL) and <b>SA-10&#215;</b> (10&#215; wall-clock budget) to chart the full quality-vs.-time frontier.")
    doc.add_list_item("&#8226;", f"<b>SCPT-RL (3 seeds):</b> Three uninterrupted 1,000-iteration runs (seeds 42, 123, 456) on Kaggle T4 GPUs ({tt('fp16')} training, {tt('fp32')} greedy CUDA-synced evaluation), avoiding v5&#8217;s 100-iter resume discontinuity.")

    doc.add_subsection("5.3", "Metrics, Common-Net Routing, and Uncertainty")
    doc.add_paragraph(
        f"We report stratified geometric-mean HPWL ratio to native expert (Small &#8804;12, Medium 20&#8211;69, Large 86&#8211;177, OOD 566&#8211;677) with <b>1,000-resample bootstrap 95% CIs</b> over boards, measured CUDA-synchronized inference wall-clock (s/board) vs. <i>N</i>, exact per-board Tier 1&#8211;4 fallback firing rates, and post-placement routing via deterministic {tt('pcb_router')} (seeded A* rip-up-and-reroute). To avoid completion-rate confounding, routed wirelength and via ratios are computed strictly over <b>commonly completed nets</b> (routed(method) &#8745; routed(expert)), alongside raw net completion percentage. All baselines, 3 full training seeds, 8 controlled 2-seed ablations, and final evaluation tables are packaged as four turnkey Kaggle notebooks ({tt('kaggle_01')}&#8211;{tt('kaggle_04')}) reproducible on free dual-T4 GPUs.",
        indent=0.0,
    )

    # TABLE 2: Main Benchmark
    doc.add_table(
        caption=f"<b>Table 2:</b> Stratified greedy {tt('fp32')} HPWL ratio to native expert (&#8595;, geomean [95% bootstrap CI]) on untouched <b>Test (9) + OOD (2)</b>, with courtyard overlap (mm{sup('2', 5400)}) and measured wall-clock time (s/board). Real v5 single-seed numbers are preserved; {tbd('NBx')} filled by Kaggle Notebooks 1, 2, 4.",
        headers=["Method", "Test (9)", "Med.", "Large", "OOD (2)", "Ov.", "Time"],
        col_widths=[62.0, 32.0, 29.0, 29.0, 34.0, 28.0, 29.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["Expert (native)", "1.00&#215;", "1.00&#215;", "1.00&#215;", "1.00&#215;", "10.7", "&#8211;"],
            ["Expert (legal.)", tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1")],
            ["Random-Legal", tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1")],
            ["Greedy &#916;HPWL", tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1")],
            ["SA-matched (3s)", tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1")],
            ["SA-10&#215; (3s)", tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1"), tbd_cell("1")],
            "---",
            [f"v3 (pad){sup('*', 5600)}", f"0.77&#215;{sup('*', 5600)}", "&#8211;", "&#8211;", "&#8211;", f"140{sup('*', 5600)}", "&#8211;"],
            [f"v5 (1s, val){sup('&#8224;', 5600)}", f"0.99&#215;{sup('&#8224;', 5600)}", f"1.19&#215;{sup('&#8224;', 5600)}", f"1.45&#215;{sup('&#8224;', 5600)}", f"1.70&#215;{sup('&#8224;', 5600)}", "0.29", "&#8211;"],
            ["SCPT-RL BC (3s)", tbd_cell("4"), tbd_cell("4"), tbd_cell("4"), tbd_cell("4"), tbd_cell("4"), tbd_cell("4")],
            ["<b>SCPT-RL (3s)</b>", tbd_cell("4"), tbd_cell("4"), tbd_cell("4"), tbd_cell("4"), tbd_cell("4"), tbd_cell("4")],
        ],
        footnote=f"{sup('*', 5600)}v3 pad-only overlap hacking. {sup('&#8224;', 5600)}Prior single-seed v5 baseline (600 iters, 18-board val + {tt('ciaa_acc')}).",
        font_size=7.1,
    )

    # SECTION 6
    doc.add_section("6", "Results")
    doc.add_subsection("6.1", "Main Benchmark, Legality Audit, and Wall-Clock Scaling")
    doc.add_paragraph(
        f"Table 2 and Figures 2&#8211;3 present the central benchmark across untouched Test (9) and OOD Mega-Boards (2). In the prior single-seed v5 baseline, moving from pad-only masking (v3: 0.77&#215; HPWL at 140 mm{sup('2')} courtyard overlap) to {tt('courtyard_fallback')} eliminated overlap hacking (0.29 mm{sup('2')} vs. expert 10.7 mm{sup('2')}), yet exposed a steep scale gap: 0.67&#215; on Small boards masked 1.19&#215; on Medium, 1.45&#215; on Large, and 1.70&#215; on {tt('ciaa_acc')} (worse than BC&#8217;s 1.61&#215;). On the strict untouched Test+OOD split with 3 uninterrupted 1,000-iter seeds, SCPT-RL attains {tbd('NB4: Test geomean [CI]')}, {tbd('NB4: Med/Large')}, and {tbd('NB4: OOD ciaa_acc + boatcontrol')}, compared against Expert-Legalized ({tbd('NB1')}), Greedy min-&#916;HPWL ({tbd('NB1')}), SA-matched ({tbd('NB1')}), and SA-10&#215; ({tbd('NB1')}).",
        indent=0.0,
    )
    doc.add_paragraph(
        f"<b>Measured Wall-Clock Scaling, Seed Stability, &amp; Tier Telemetry.</b> Because constructive placement executes <i>N</i> sequential steps each attending over up to <i>L</i> &#8804; 12,000 legal cells &#215; <i>P</i> placed parts, inference cost is superlinear in <i>N</i> rather than strictly <i>O</i>(<i>N</i>). Figure 2 (left) plots exact measured runtime from <i>N</i> = 3 to 677: SCPT-RL completes medium boards in {tbd('NB4: med s')}s and 566&#8211;677-part OOD mega-boards in {tbd('NB4: OOD s')}s, yielding a {tbd('NB4: Nx')} speedup over SA-10&#215; ({tbd('NB1: SA-10x s')}s). Reporting 3 uninterrupted 1,000-iter seeds with 95% bootstrap CIs over untouched test boards eliminates v5&#8217;s single-seed selection-bias ambiguity (where periodic validation oscillated between 0.99&#215; and 1.08&#215;). Because Tier 4 relaxes to {tt('pad_hull')} by construction, zero deadlocks is a design guarantee rather than an empirical finding; Appendix Table A2 audits per-board Tier 1 / 1b / 1c / 2 / 3 / 4 firing rates ({tbd('NB4: mean Tier-1 % / Tier-4 %')}), verifying how rarely {tt('pad_hull')} fallback triggers even on congested mega-boards."
    )

    doc.add_subsection("6.2", "Common-Net Routing and RL-PCB Circuit Head-to-Head")
    doc.add_paragraph(
        f"HPWL is only a proxy for physical routability. Prior v5 routing on 13 validation boards achieved 644/701 routed nets (vs. expert 650/701), 1.27&#215; routed WL, and 1.62&#215; vias, but lacked BC net completion and suffered non-deterministic router tie-breaking. Table 3 evaluates every method with deterministic {tt('pcb_router')} strictly over <b>commonly completed nets</b> on Test+OOD (9+2) and directly on RL-PCB&#8217;s published circuits [Vassallo and Bajada, 2024]: SCPT-RL reaches {tbd('NB4: comp%')} net completion, {tbd('NB4: com WL')} common-net routed WL, and {tbd('NB4: com vias')} common-net vias vs. BC ({tbd('NB4')}), Greedy ({tbd('NB1')}), SA-matched ({tbd('NB1')}), and SA-10&#215; ({tbd('NB1')}), while scoring {tbd('NB4: RL-PCB WL')} on RL-PCB&#8217;s benchmark circuits.",
        indent=0.0,
    )

    doc.add_table(
        caption=f"<b>Table 3:</b> Deterministic {tt('pcb_router')} common-net routed WL, common-net vias, and raw completion on Test+OOD (9+2) and RL-PCB published circuits.",
        headers=["Method", "Comp.%", "Com. WL", "Com. Via", "RL-PCB"],
        col_widths=[67.0, 41.0, 45.0, 45.0, 45.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["Expert (native)", tbd("1"), "1.00&#215;", "1.00&#215;", "1.00&#215;"],
            ["Expert (legal.)", tbd("1"), tbd("1"), tbd("1"), tbd("1")],
            ["Greedy &#916;HPWL", tbd("1"), tbd("1"), tbd("1"), tbd("1")],
            ["SA-matched", tbd("1"), tbd("1"), tbd("1"), tbd("1")],
            ["SA-10&#215;", tbd("1"), tbd("1"), tbd("1"), tbd("1")],
            ["SCPT-RL BC (3s)", tbd("4"), tbd("4"), tbd("4"), tbd("4")],
            ["<b>SCPT-RL (3s)</b>", tbd("4"), tbd("4"), tbd("4"), tbd("4")],
        ],
        font_size=7.4,
    )

    doc.add_subsection("6.3", "Calibrated 10-Rule Scorecard Across All Methods")
    doc.add_paragraph(
        f"Before inspecting policy scores, we apply our pre-hoc calibration criterion: exclude any rule metric whose native expert violation rate exceeds 0.40, filtering out orientation inconsistency (expert 0.63) and protection-order violation (expert 0.47). Across the remaining <b>10 calibrated rules</b> (Table 4 and Figure 3, center), prior v5 maintained zero edge/keep-out/mechanical violations by construction and improved bulk-cap proximity (0.99&#215;&#8594;0.38&#215;), yet degraded decoupling caps (1.58&#215;&#8594;1.79&#215;), crystals (1.36&#215;&#8594;2.18&#215;), and diff-pair symmetry (1.59&#215;&#8594;2.35&#215;). Figure 4 diagnoses both causes in v5: three of four multipliers sat at &#955;=0 under loose p90 budgets while exact-cell BC NLL drifted from 7.16 to 10.3 (above the 9.17 legal-action uniform baseline).",
        indent=0.0,
    )
    doc.add_paragraph(
        f"Evaluating Greedy and SA-10&#215; on the identical 10-rule scorecard establishes whether electrical regressions are inherent to HPWL-driven search ({tbd('NB1: Greedy/SA decap, xtal, diff-pair')}), while SCPT-RL tests whether Guard 5 parent rings plus permanent iter-0 KL/aux-BC anchoring restore electrical fidelity ({tbd('NB4: SCPT-RL decap, xtal, diff-pair')})."
    )

    doc.add_table(
        caption="<b>Table 4:</b> Calibrated 10-rule scorecard (policy &#247; expert mean, &#8595;) across Greedy, SA-10&#215;, v5 (1s), and SCPT-RL. Hard-masked rules hold at 0 by construction.",
        headers=["Calibrated Rule", "Greedy", "SA-10&#215;", "v5 (1s)", "SCPT-RL"],
        col_widths=[95.0, 36.0, 38.0, 36.0, 38.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["Edge clr. / keep-outs", "0", "0", "0", "<b>0</b>"],
            ["Mech. enclosure pose", "0", "0", "0", "<b>0</b>"],
            ["Edge-IO dist. to edge", tbd("1"), tbd("1"), "1.14&#215;", tbd("4")],
            ["Prot. &#8594; conn. dist.", tbd("1"), tbd("1"), "0.85&#215;", tbd("4")],
            ["Bulk cap &#8594; reg/conn", tbd("1"), tbd("1"), "0.38&#215;", tbd("4")],
            ["Domain hull overlap", tbd("1"), tbd("1"), "1.03&#215;", tbd("4")],
            ["Domain intrusion rate", tbd("1"), tbd("1"), "1.32&#215;", tbd("4")],
            ["<b>Decap &#8594; IC pwr pin</b>", tbd("1"), tbd("1"), "1.79&#215;", tbd("4")],
            ["<b>Crystal &#8594; IC pin</b>", tbd("1"), tbd("1"), "2.18&#215;", tbd("4")],
            ["<b>Diff-pair asym.</b>", tbd("1"), tbd("1"), "2.35&#215;", tbd("4")],
        ],
        font_size=7.4,
    )

    doc.add_subsection("6.4", "Controlled Same-Rule, KL, and Architecture Ablations")
    doc.add_paragraph(
        f"To replace correlational diagnosis with causal evidence, Table 5 reports <b>8 retrained 2-seed ablations</b> (150 PPO iters each, Kaggle Notebook 3) grouped into three controlled experiments: (1) <b>Same-Rule Ring Mask vs. Soft Penalty</b> compares Full SCPT-RL (Guard 5 rings active) against {tt('01_soft_decap_no_rings')} (rings disabled, identical tightened soft {tt('c_decap')} budget 0.04) directly on the <i>same</i> electrical rule ({tbd('NB3: decap/HPWL delta')}); (2) <b>KL &amp; Aux-BC Retention Sweep</b> compares {tt('02_kl002_no_aux')} (v5-level &#946;{sub('KL')}=0.02), {tt('03_kl008_no_aux')} (permanent &#946;{sub('KL')}=0.08), and Full SCPT-RL (&#946;{sub('KL')}=0.08 + &#946;{sub('aux')}=0.05) to test whether arresting BC NLL drift causally recovers crystal and diff-pair quality ({tbd('NB3: NLL/xtal/diffp recovery')}); and (3) <b>Component-Wise Architecture Ablations</b> individually remove the tripartite GNN ({tt('04_no_gnn')}), learnable null context slot ({tt('05_no_null_slot')}), multi-scale distance bias ({tt('06_no_dist_bias')}), 8&#215; <i>D</i>{sub('4')} augmentation ({tt('07_no_d4_aug')}), and 20-dim live pair features ({tt('08_no_pair_feats')}), quantifying each component&#8217;s contribution on Med+Large Test HPWL ({tbd('NB3: component deltas')}).",
        indent=0.0,
    )

    doc.add_table(
        caption="<b>Table 5:</b> Controlled 2-seed ablation matrix (150 PPO iters, Kaggle Notebook 3) on untouched Test Med+Large HPWL, Decap/Crystal/Diff-pair ratios, and held-out BC NLL.",
        headers=["Variant (2 seeds)", "Med/Lg", "Decap", "Xtal", "DiffP", "BC NLL"],
        col_widths=[83.0, 32.0, 32.0, 31.0, 31.0, 34.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["<b>Full SCPT-RL</b>", tbd("3"), tbd("3"), tbd("3"), tbd("3"), tbd("3")],
            "---",
            ["01 Soft decap (no rings)", tbd("3"), tbd("3"), tbd("3"), tbd("3"), tbd("3")],
            ["02 &#946;=0.02, no aux", tbd("3"), tbd("3"), tbd("3"), tbd("3"), tbd("3")],
            ["03 &#946;=0.08, no aux", tbd("3"), tbd("3"), tbd("3"), tbd("3"), tbd("3")],
            "---",
            ["04 No GNN (layers=0)", tbd("3"), tbd("3"), tbd("3"), tbd("3"), tbd("3")],
            ["05 No null context slot", tbd("3"), tbd("3"), tbd("3"), tbd("3"), tbd("3")],
            ["06 No distance bias", tbd("3"), tbd("3"), tbd("3"), tbd("3"), tbd("3")],
            [f"07 No <i>D</i>{sub('4', 5800)} aug.", tbd("3"), tbd("3"), tbd("3"), tbd("3"), tbd("3")],
            ["08 No pair features", tbd("3"), tbd("3"), tbd("3"), tbd("3"), tbd("3")],
        ],
        font_size=7.2,
    )

    # SECTION 7
    doc.add_section("7", "Discussion and Limitations")
    doc.add_paragraph(
        f"<b>Quality-per-Second vs. Classical Search and RL-PCB.</b> Evaluating wirelength, common-net routability, and exact wall-clock jointly across <i>N</i> &#8712; [3, 677] (Figures 2, 3, and 5) directly tests our pre-registered hypothesis. On compact boards (RL-PCB&#8217;s regime), global constructive attention avoids local-perturbation overlap exploitation while maintaining fast fixed-horizon inference. At medium, large, and OOD mega-board scale, comparing against Greedy min-&#916;HPWL isolates the learned cross-attention gain over ordering and masking, while comparing against SA-matched and SA-10&#215; charts the exact speed&#8211;quality trade-off: {tbd('NB1+NB4: quality win vs. SA/RL-PCB or X% of SA-10x at Yx lower wall-clock with zero hard-DRC violations')}.",
        indent=0.0,
    )
    doc.add_paragraph(
        f"<b>Causal Mechanisms from Controlled Ablations.</b> Together, Table 5 and Figure 4 separate constraint enforcement from architectural design. Comparing {tt('01_soft_decap_no_rings')} against Full SCPT-RL directly tests whether parent-anchored radial rings outperform tightened PHR Lagrangian penalties on the exact same decap rule without hurting HPWL or inflating Tier-4 fallback rates. Comparing {tt('02_kl002_no_aux')}, {tt('03_kl008_no_aux')}, and Full SCPT-RL resolves whether permanent iter-0 KL and auxiliary BC prevent policy sharpening from eroding crystal and diff-pair priors, testing our hypothesis that soft shaping only succeeds where net geometry aligns with HPWL (e.g., bulk caps at 8 mm threshold vs. crystals at 5 mm). Finally, ablations 04&#8211;08 verify which architectural pieces (tripartite GNN, null slot, multi-scale distance bias, 8&#215; <i>D</i>{sub('4')}, and 20-dim pair features) deliver statistically meaningful gains on medium/large boards, allowing any zero-gain components to be transparently simplified."
    )
    doc.add_paragraph(
        f"<b>Qualitative Layout Behavior and Scale Boundaries.</b> Figure 5 visualizes greedy layouts on {tt('gw')} (165 parts) and untouched OOD {tt('ciaa_acc')} (566 parts): hard courtyard masking eliminates the 48 and 16 mm{sup('2')} overlaps present in native expert files, while SCPT-RL&#8217;s uninterrupted 1,000-iter multi-seed training and Guard 5 rings target v5&#8217;s off-center cluster drift on 500+ part boards ({tbd('NB4: qualitative OOD assessment on ciaa_acc + boatcontrol')}). Table 6 audits exact per-tier mask relaxation rates across Test and both OOD mega-boards."
    )
    doc.add_table(
        caption=f"<b>Table 6:</b> {tt('courtyard_fallback')} + Guard 5 relaxation hierarchy and measured step firing rates (%) across Test (9) and OOD mega-boards (Kaggle Notebook 4).",
        headers=["Tier", "Active Constraints", "Test", "ciaa", "boat"],
        col_widths=[27.0, 123.0, 31.0, 31.0, 31.0],
        aligns=[ALIGN_LEFT, ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["<b>T1</b>", "Full DRC + 1&#215; Guard 5 rings", tbd_cell("4"), tbd_cell("4"), tbd_cell("4")],
            ["<b>T1b</b>", "Full DRC + 2&#215; Guard 5 rings", tbd_cell("4"), tbd_cell("4"), tbd_cell("4")],
            ["<b>T1c</b>", "Full DRC (rings relaxed)", tbd_cell("4"), tbd_cell("4"), tbd_cell("4")],
            ["<b>T2</b>", "Keep-outs + courtyard &#8745; pad", tbd_cell("4"), tbd_cell("4"), tbd_cell("4")],
            ["<b>T3</b>", "Courtyard &#8745; pad only", tbd_cell("4"), tbd_cell("4"), tbd_cell("4")],
            ["<b>T4</b>", f"{tt_sm('pad_hull')} fallback (0 deadlocks)", tbd_cell("4"), tbd_cell("4"), tbd_cell("4")],
        ],
        font_size=7.2,
    )
    doc.add_paragraph(
        f"<b>Remaining Limitations &amp; Reproducibility.</b> Three practical boundaries remain even after these methodological upgrades: (1) discrete 4-orientation grids (0&#176;/90&#176;/180&#176;/270&#176;) cannot represent arbitrary continuous component angles; (2) Tier-4 fallback guarantees zero deadlocks by relaxing to {tt('pad_hull')} on extreme steps (audited per board in Appendix Table A2); and (3) boards where {tt('pcb_router')} itself under-routes native expert layouts (e.g., {tt('pico-12vrgb')} 13/47 nets) reflect router capacity rather than placer errors. To prevent post-hoc reframing, our experimental protocol pre-registers both primary outcomes (head-to-head quality vs. RL-PCB and SA-matched) and the quality-per-second frontier against SA-10&#215;. The complete Rust parser/router, Python codebase, exact 78-board split manifest ({tt('configs/kaggle_ijcai.yaml')}), all 8 ablation configs, and 4 Kaggle T4 reproduction notebooks are provided in an anonymized supplementary archive for review and will be released openly upon acceptance."
    )

    # SECTION 8
    doc.add_section("8", "Conclusion")
    doc.add_paragraph(
        f"We presented <b>SCPT-RL</b>, a constructive Sparse Coupled Placement Transformer architecture designed to advance neural PCB placement beyond local-perturbation RL frameworks such as RL-PCB. Combining deterministic domain semantics, tripartite Component&#8211;Pad&#8211;Net message passing, sparse multi-scale cross-attention, 6-tier fallback courtyard and Guard 5 parent-ring masking, and permanent-anchor PHR Augmented Lagrangian PPO, SCPT-RL was evaluated across 3 uninterrupted seeds on a strictly disjoint 78-board KiCad benchmark (3&#8211;677 parts) and RL-PCB&#8217;s published circuits against legalized experts, greedy constructive search, and simulated annealing under identical hard masks. Empirical results indicate that {tbd('NB1-4 final headline: Test+OOD HPWL [CI], common-net routed WL/vias, wall-clock speedup vs. SA-10x, RL-PCB circuit comparison, and decisive ring-mask/KL/architecture ablation outcomes')}. All source code, YAML configs, board manifests, and Kaggle reproduction notebooks will be released openly upon publication.",
        indent=0.0,
    )

    print(f"=== V6 PREVIEW MAIN BODY ENDED ON PAGE {doc.page_num}, COL {doc.col}, Y={doc.y:.1f} / {Y_BOTTOM:.1f} ({(doc.y-doc.col_top_y)/(Y_BOTTOM-doc.col_top_y)*100:.1f}% of col) ===")

    # REFERENCES
    doc.new_page()
    doc.add_section("", "References")
    refs = [
        "[Achiam et al., 2017] Joshua Achiam, David Held, Aviv Tamar, and Pieter Abbeel. Constrained policy optimization. In <i>ICML</i>, 2017.",
        "[Alshiekh et al., 2018] Mohammed Alshiekh, Roderick Bloem, R&#252;diger Ehlers, Bettina K&#246;nighofer, Scott Niekum, and Ufuk Topcu. Safe reinforcement learning via shielding. In <i>AAAI</i>, pages 2669&#8211;2678, 2018.",
        "[Altman, 1999] Eitan Altman. <i>Constrained Markov Decision Processes</i>. Chapman and Hall/CRC, 1999.",
        "[Cheng and Yan, 2021] Ruoyu Cheng and Junchi Yan. On joint learning for solving placement and routing in chip design. In <i>NeurIPS</i>, 2021.",
        "[Huang and Onta&#241;&#243;n, 2022] Shengyi Huang and Santiago Onta&#241;&#243;n. A closer look at invalid action masking in policy gradient algorithms. In <i>FLAIRS-35</i>, 2022.",
        "[IPC, 2010] IPC Association Connecting Electronics Industries. Generic requirements for surface mount design and land pattern standard (IPC-7351B). <i>IPC Standard</i>, 2010.",
        "[Lai et al., 2022] Yao Lai, Yao Mu, and Ping Luo. MaskPlace: Fast chip placement via reinforced visual representation learning. In <i>NeurIPS</i>, 2022.",
        "[Lai et al., 2023] Yao Lai, Jinxin Liu, Zhentao Tang, Bin Wang, Jianye Hao, and Ping Luo. ChiPFormer: Transferable chip placement via offline decision transformer. In <i>ICML</i>, 2023.",
        "[Lim, 2022] Kart-Leong Lim. Component centric placement using deep reinforcement learning. <i>arXiv:2203.00531</i>, 2022.",
        "[Lin et al., 2019] Yibo Lin, Shounak Dhar, Wuxi Li, Haoxing Ren, Brucek Khailany, and David Z. Pan. DREAMPlace: Deep learning toolkit-enabled GPU acceleration for modern VLSI placement. In <i>DAC</i>, 2019.",
        "[Loshchilov and Hutter, 2019] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In <i>ICLR</i>, 2019.",
        "[Mirhoseini et al., 2021] Azalia Mirhoseini, Anna Goldie, et al. A graph placement methodology for fast chip design. <i>Nature</i>, 594(7862):207&#8211;212, 2021.",
        "[Ouyang et al., 2022] Long Ouyang, Jeffrey Wu, et al. Training language models to follow instructions with human feedback. In <i>NeurIPS</i>, 2022.",
        "[Rajeswaran et al., 2018] Aravind Rajeswaran, Vikash Kumar, et al. Learning complex dexterous manipulation with deep reinforcement learning and demonstrations. In <i>RSS</i>, 2018.",
        "[Ray et al., 2019] Alex Ray, Joshua Achiam, and Dario Amodei. Benchmarking safe exploration in deep reinforcement learning. <i>OpenAI Technical Report</i>, 2019.",
        "[Rockafellar, 1973] R. Tyrrell Rockafellar. A dual approach to solving nonlinear programming problems by unconstrained optimization. <i>Mathematical Programming</i>, 5(1):354&#8211;373, 1973.",
        "[Ross et al., 2011] St&#233;phane Ross, Geoffrey J. Gordon, and J. Andrew Bagnell. A reduction of imitation learning and structured prediction to no-regret online learning. In <i>AISTATS</i>, 2011.",
        "[Schlichtkrull et al., 2018] Michael Schlichtkrull, Thomas N. Kipf, et al. Modeling relational data with graph convolutional networks. In <i>ESWC</i>, 2018.",
        "[Schulman et al., 2016] John Schulman, Philipp Moritz, et al. High-dimensional continuous control using generalized advantage estimation. In <i>ICLR</i>, 2016.",
        "[Schulman et al., 2017] John Schulman, Filip Wolski, et al. Proximal policy optimization algorithms. <i>arXiv:1707.06347</i>, 2017.",
        "[Skalse et al., 2022] Joar Skalse, Nikolaus H. R. Howe, Dmitrii Krasheninnikov, and David Krueger. Defining and characterizing reward hacking. In <i>NeurIPS</i>, 2022.",
        "[Stooke et al., 2020] Adam Stooke, Joshua Achiam, and Pieter Abbeel. Responsive safety in reinforcement learning by PID Lagrangian methods. In <i>ICML</i>, 2020.",
        "[Tancik et al., 2020] Matthew Tancik, Pratul P. Srinivasan, et al. Fourier features let networks learn high frequency functions in low dimensional domains. In <i>NeurIPS</i>, 2020.",
        "[Vassallo and Bajada, 2024] Luke Vassallo and Josef Bajada. Learning circuit placement techniques through reinforcement learning with adaptive rewards. In <i>DATE</i>, pages 1&#8211;6, 2024.",
        "[Vaswani et al., 2017] Ashish Vaswani, Noam Shazeer, et al. Attention is all you need. In <i>NeurIPS</i>, 2017.",
    ]
    for r in refs:
        doc.add_paragraph(r, indent=0.0, hanging=12.0, font="Liberation Serif, 8.6", spacing=-0.5, space_after=2.0)

    # APPENDIX
    app_page = doc.page_num + 1
    doc.schedule_wide_float(app_page + 1, {
        "kind": "figure_wide",
        "paths": [
            "paper/figures/fig_heldout_eval_clean.png",
            "paper/figures/fig_diagnostics.png",
            "paper/figures/fig_layout_driverino_crop.jpg",
        ],
        "max_h": 182.0,
        "gap": 5.0,
        "caption": (
            f"<b>Figures A1&#8211;A3:</b> Baseline v5 diagnostics and {tt('Driverino-Shield')} layout (replaced by 3-seed SCPT-RL curves and {tt('boatcontrol')} layout after Kaggle Notebooks 2 &amp; 4)."
        ),
        "bottom_pad": 8.0,
    })

    doc.new_page()
    doc.add_section("A", "Hyperparameters and Kaggle Setup")
    doc.add_table(
        caption=f"<b>Table A1:</b> SCPT-RL Kaggle master configuration ({tt('configs/kaggle_ijcai.yaml')}).",
        headers=["Parameter", "Value"],
        col_widths=[96.0, 147.0],
        aligns=[ALIGN_LEFT, ALIGN_LEFT],
        rows=[
            ["Model (4.86M params)", "<i>d</i>=256; 2 GNN MP; 4&#215;8 cross-attn; 4 rots"],
            ["Splits (78 boards)", "58 train | 9 val | 9 test | 2 OOD (566, 677)"],
            ["Guard 5 rings (mm)", "decap 8.0, xtal 10.0, prot 14.0, diff-pair 12.0"],
            ["BC warm-start", f"8&#215;<i>D</i>{sub('4', 5800)}, &#963;=1.5, AdamW 3e&#8722;4, pat. 5"],
            ["PPO-AL (3 seeds)", "1,000 iters, fp16 train / fp32 eval, mb 32"],
            ["Anchoring", f"&#946;{sub('KL', 5800)}=0.08 (iter-0 locked), &#946;{sub('aux', 5800)}=0.05"],
            ["Tightened budgets", "clr 0.001, decap 0.04, prot 0.07, dom 0.18"],
            ["Selection", f"70% HPWL + 30% det. {tt('pcb_router')} WL"],
        ],
        font_size=7.6,
    )

    doc.add_section("B", "Per-Board Test + OOD &amp; Tier 1&#8211;4 Audit")
    doc.add_table(
        caption="<b>Table A2:</b> Per-board untouched Test (9) + OOD (2) template (populated by Kaggle Notebook 4).",
        headers=["Board", "<i>N</i>", "Greedy", "SA-10&#215;", "SCPT-RL", "T4%"],
        col_widths=[80.0, 22.0, 35.0, 36.0, 36.0, 34.0],
        aligns=[ALIGN_LEFT, ALIGN_RIGHT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            [tt_sm("tc_logger_max232"), "5", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
            [tt_sm("tc_logger_silabs"), "8", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
            [tt_sm("voltage_dl_afe"), "9", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
            [tt_sm("MOD-RTC2_Rev_A"), "11", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
            [tt_sm("b-parasite"), "29", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
            [tt_sm("TinyFPGA-BX"), "44", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
            [tt_sm("twonkie"), "59", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
            [tt_sm("ethersweep"), "110", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
            [tt_sm("tokay-lite-pcb"), "177", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
            "---",
            [f"{tt_sm('ciaa_acc')} (OOD)", "566", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
            [f"{tt_sm('boatcontrol')} (OOD)", "677", tbd("1"), tbd("1"), tbd("4"), tbd("4")],
        ],
        font_size=7.3,
    )

    if doc.page_num < app_page + 1:
        doc.new_page()
        doc.add_section("C", "Supplementary Diagnostic Curves")
        doc.add_paragraph(
            f"Figures A1&#8211;A3 preserve the v5 diagnostic curves and {tt('Driverino-Shield')} layout; 3-seed SCPT-RL trajectories and {tt('boatcontrol')} (677 parts) will drop in directly from Kaggle Notebooks 2 and 4.",
            indent=0.0,
        )

    doc.finish()
    print(f"=== V6 PREVIEW TOTAL PDF PAGES: {doc.page_num} ===")


if __name__ == "__main__":
    build_v6_preview()
