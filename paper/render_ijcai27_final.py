#!/usr/bin/env python3
"""Render exact 7-page IJCAI 2027 double-blind manuscript for SCPT-RL with verified NB4 metrics."""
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


def tt_sm(s: str) -> str:
    return f'<span font_family="Liberation Mono" size="6500">{s}</span>'


def build_final_paper():
    doc = IJCAIDocument("paper/scpt_rl_ijcai2027.pdf", show_page_numbers=True)

    # Full-width top-of-page figures matching paper/main.tex
    doc.schedule_wide_float(3, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_architecture.png"],
        "max_h": 144.0,
        "caption": (
            f"<b>Figure 1:</b> SCPT-RL architecture (4,865,306 params): Rust {tt('pcb_parser')} and semantic tagger feed "
            f"{tt('HeteroPCBEncoder')} (1.13M), {tt('SCPTPolicy')} cross-attention + &#916;HPWL residual (3.40M) "
            f"under the 6-tier {tt('courtyard_fallback')} + Guard 5 mask, and detached {tt('ValueHeads')} (335K) trained via "
            f"8&#215; <i>D</i>{sub('4')} BC &#8594; PHR PPO-AL + iter-0 KL."
        ),
        "bottom_pad": 5.0,
    })

    doc.schedule_wide_float(4, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_scaling_pareto.png"],
        "max_h": 141.0,
        "caption": (
            f"<b>Figure 2:</b> <b>(a)</b> Measured wall-clock time (s) vs. placeable <i>N</i> &#8712; [5, 631] (log&#8211;log) "
            f"on held-out Test (9) + OOD (2) (631-part {tt('boatcontrol')}: SCPT-RL 59.3 s vs. SA-10&#215; 595 s, 10.0&#215; speedup). "
            f"<b>(b)</b> Quality-vs.-time frontier on held-out Test (9) (95% bootstrap CIs): &#916;HPWL residual &amp; Guard 5 rings shift SCPT-RL from "
            f"1.14&#215; / 1.04&#215; to 0.74&#215; (beating SA-matched 1.00&#215;, matching SA-10&#215; 0.70&#215; at 10.1&#215; speedup); Greedy (0.63&#215;) &amp; Greedy-Shaped (0.65&#215;) lead CPU HPWL."
        ),
        "bottom_pad": 5.0,
    })

    doc.schedule_wide_float(5, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_empirical_results.png"],
        "max_h": 132.0,
        "caption": (
            f"<b>Figure 3:</b> Verified empirical summary on held-out Test (9) + OOD (2). "
            f"<b>(a)</b> Scale-stratified HPWL/expert (3-seed SCPT-RL &amp; Greedy-Shaped). "
            f"<b>(b)</b> 2-seed ablation &#916;HPWL vs. Full (+Pot.) (0.73&#215; Test / 1.23&#215; OOD): removing &#916;HPWL potential (09, +0.42&#215;/+0.99&#215;) "
            f"and removing Guard 5 rings mask-off (01, +0.31&#215;/+0.86&#215;) dominate every other factor. "
            f"<b>(c)</b> Deterministic {tt('pcb_router')} common-net routed WL vs. vias."
        ),
        "bottom_pad": 5.0,
    })

    doc.schedule_wide_float(6, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_lagrangian.png", "paper/figures/fig_bc_drift.png"],
        "side_by_side": True,
        "width_fracs": [0.42, 0.58],
        "max_h": 98.0,
        "gap": 6.0,
        "caption": (
            f"<b>Figure 4:</b> Pre-potential diagnostic run (600 iters) motivating Guard 5 rings and iter-0 KL anchoring. "
            f"<b>Left:</b> Only &#955;{sub('c_decap')} bound (&#8594;5.2) under loose p90 budgets. "
            f"<b>Right:</b> Exact-cell BC NLL drifted 7.16 &#8594; 10.3 (above 9.17 legal uniform), mirroring 1,000-iter (&#8722;Pot.) drift (1.14&#215; &#8594; 1.45&#215;)."
        ),
        "bottom_pad": 5.0,
    })

    doc.schedule_wide_float(7, {
        "kind": "figure_wide",
        "paths": [
            "paper/figures/fig_layout_gw_crop.jpg",
            "paper/figures/fig_layout_ciaa_crop.jpg",
        ],
        "max_h": 110.0,
        "gap": 4.0,
        "caption": (
            f"<b>Figure 5:</b> Pre-potential diagnostic layouts on {tt('gw')} (165 parts, top) and OOD {tt('ciaa_acc')} (566 parts, bottom): "
            f"hard masking removes native overlap (48/16 &#8594; 0 mm{sup('2')}) while exposing the off-center collapse (1.70&#215;) that motivated Eq. (4) (cutting {tt('ciaa_acc')} to 1.10&#215; [s123: 0.94&#215;])."
        ),
        "bottom_pad": 5.0,
    })

    # Page 1 Title & Double-Blind Authors
    doc.start_page1_title(
        "SCPT-RL: Constructive Hard Masking and Physics-Informed\nPlacement Transformers for Multi-Domain PCBs",
        "Anonymous Authors",
        "",
        "",
    )

    doc.add_abstract(
        f"Automating printed circuit board (PCB) placement under strict physical and electrical rules remains challenging at production scale. We propose <b>SCPT-RL</b>, a constructive framework combining deterministic domain tagging, 6-tier courtyard and Guard 5 parent-ring masking, a tripartite Component&#8211;Pad&#8211;Net GNN, a Sparse Coupled Placement Transformer, and an exact &#916;HPWL energy residual trained via 8&#215; <i>D</i>{sub('4')} behavioral cloning and PHR Augmented Lagrangian PPO. Across 78 KiCad boards (up to 677 parts) and 7 unseen RL-PCB circuits under identical masks, our audit yields a clear finding: <b>parent-first ordering and hard 6-tier/Guard 5 masking drive most gains</b>, enabling 1.38&#8211;1.58 s CPU greedy baselines (HPWL-only and CMDP cost-shaped) to reach 0.63&#8211;0.65&#215; expert HPWL and strong myopic rule compliance. Meanwhile, 3-seed SCPT-RL reaches 0.74&#215; HPWL (0.76&#215; routed WL, 0.47&#215; on RL-PCB circuits, 0.00% pad-fallback), beating per-board time-matched SA on 11/11 boards (paired ratio 0.701 [0.620, 0.779]), matching 10&#215;-budget SA (1.024) at 10.1&#215; speedup, and outperforming cost-shaped greedy on OOD mega-boards (1.24&#215; vs. 1.29&#215;; {tt('boatcontrol')} 1.40&#215; vs. 1.71&#215;). Ablations confirm the &#916;HPWL residual (+0.42&#215;/+0.99&#215;) and show Guard 5 rings strictly outperform soft PHR penalties on identical rules (11/11 boards, 0.691 [0.621, 0.757])."
    )

    # SECTION 1
    doc.add_section("1", "Introduction")
    doc.add_paragraph(
        "Component placement is a pivotal bottleneck in printed circuit board (PCB) electronic design automation (EDA). Given a netlist of heterogeneous electrical parts&#8212;microcontrollers, voltage regulators, RF modules, connectors, crystals, decoupling capacitors, and protection devices&#8212;an engineer must assign each part a 2D pose and orientation that minimizes interconnect length while guaranteeing manufacturability, clearance, electrical proximity, and multi-layer routability [IPC, 2010]. Unlike VLSI macro placement [Mirhoseini et al., 2021; Lin et al., 2019], practical PCBs combine extreme footprint aspect-ratio variance, enclosure-fixed mechanical interfaces, explicit keep-out polygons, mixed-signal ground domains, and pin-level electrical rules.",
        indent=0.0,
    )
    doc.add_paragraph(
        f"End-to-end RL for KiCad PCB placement was pioneered by <b>RL-PCB</b> [Vassallo and Bajada, 2024], which models placement as cellular-automata-inspired iterative perturbation: components apply continuous displacement updates (TD3/SAC) from local neighborhood observations under an adaptive reward balancing half-perimeter wirelength (HPWL) and soft overlap penalties. While RL-PCB beat simulated annealing (SA-PCB) by 17&#8211;21% in routed wirelength on compact circuits, scaling to production KiCad boards exposes four structural bottlenecks: (1) local observations lack global multi-hop netlist coupling; (2) soft overlap rewards permit collision exploitation (&#8220;overlap hacking&#8221; [Skalse et al., 2022], seen in our pad-only baseline at 0.77&#215; HPWL with 140 mm{sup('2')} courtyard overlap); (3) generic rewards omit mechanical locking, keep-outs, HV creepage, and parent&#8211;child electrical rules; and (4) iterative perturbation scales poorly compared to fixed-horizon constructive placement."
    )
    doc.add_paragraph(
        "We propose <b>SCPT-RL</b> (Sparse Coupled Placement Transformer with Reinforcement Learning) and investigate whether global constructive cross-attention paired with hard geometric/parent-ring masking and a physics-informed wirelength potential delivers competitive quality-per-second on strictly legal multi-domain PCBs across medium, large, and 500+-part boards. Our contributions are fourfold:"
    )
    doc.add_list_item("1.", f"<b>Constructive Domain-Aware Architecture:</b> Deterministic 14-role/4-domain tagging, 6-tier {tt('courtyard_fallback')} + Guard 5 masking, tripartite GNN, 4-layer Sparse Coupled Placement Transformer with distance biases and null slot (via stabilizers), and an exact &#916;HPWL residual (4,865,306 params).")
    doc.add_list_item("2.", f"<b>Disjoint 78-Board Benchmark &amp; Baselines:</b> 58 train, 9 val, 9 held-out test, and 2 OOD mega-boards (566&#8211;677 parts, including strictly fresh {tt('boatcontrol')}) plus 7 unseen RL-PCB circuits, benchmarked across 3 seeds against experts, greedy min-&#916;HPWL, and per-board matched/10&#215; SA with paired CIs and common-net routing.")
    doc.add_list_item("3.", f"<b>Eight Controlled 2-Seed Ablations (9-Variant Matrix):</b> Retrained ablations isolating the &#916;HPWL residual, true mask-off Guard 5 rings vs. soft PHR penalties on identical rules, 8&#215; <i>D</i>{sub('4')} aug., pair features, distance bias, GNN, null slot, and KL anchoring (&#946;{sub('KL')} &#8712; &#123;0.02, 0.08&#125;).")
    doc.add_list_item("4.", f"<b>Candid Diagnosis of Masking vs. RL:</b> Controlled evidence that &#916;HPWL residuals (+0.42&#215;/+0.99&#215;) and Guard 5 rings (+0.31&#215;/+0.86&#215;) drive legality and scale, while greedy min-&#916;HPWL under our mask beats RL on pure wirelength (0.63&#215; vs. 0.74&#215;) and SCPT-RL beats matched SA on 11/11 boards.")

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
            ["Action space", "Continuous (&#916;<i>x</i>, &#916;<i>y</i>, &#916;&#952;)", "Discrete 4 &#215; <i>H</i> &#215; <i>W</i> + &#916;HPWL residual"],
            ["Collisions &amp; DRC", "Soft adaptive reward penalty (HPWL + ov.)", "6-tier hard mask + Guard 5 parent rings"],
            ["Domain semantics", "Generic pins/bodies (no keep-outs/lock)", "14 roles, 4 domains, lock, keep-outs, HV, RF"],
            ["Training regime", "From-scratch TD3 / SAC", f"8&#215; <i>D</i>{sub('4', 6000)} BC &#8594; PHR PPO-AL + iter-0 KL"],
            ["Evaluation scope", "Compact circuits vs. SA-PCB + routing", "78 KiCad (3&#8211;677) + RL-PCB, SA/Greedy, 10-rule"],
        ],
        font_size=7.45,
    )

    doc.add_subsection("2.2", "Constrained RL, Shielding, and Imitation Priors")
    doc.add_paragraph(
        "Constrained MDPs [Altman, 1999] are solved via CPO [Achiam et al., 2017], PPO-Lagrangian [Ray et al., 2019], PID-Lagrangian [Stooke et al., 2020], or Powell&#8211;Hestenes&#8211;Rockafellar (PHR) augmented Lagrangians [Rockafellar, 1973]. Safe-RL shielding [Alshiekh et al., 2018] and invalid action masking [Huang and Onta&#241;&#243;n, 2022] prevent illegal transitions prior to execution; SCPT-RL extends this to courtyard, keep-out, creepage, and parent-anchored electrical rings. Behavioral cloning warm-starts [Ross et al., 2011; Rajeswaran et al., 2018] with permanent KL anchoring [Ouyang et al., 2022] prevent dense wirelength gradients from erasing domain-separation and electrical layout conventions.",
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
        f"<b>Adaptive Discrete Action Space.</b> We discretize the canvas at base resolution &#916;{sub('0')} = 0.5 mm, coarsening adaptively to &#916; = &#8730;(<i>W</i>{sub('B')}<i>H</i>{sub('B')}/<i>L</i>{sub('max')}) whenever cells exceed <i>L</i>{sub('max')} = 12,000. At step <i>t</i>, the agent selects a flat action <i>a</i>{sub('t')} &#8712; &#123;0..3&#125; &#215; &#123;0..<i>H</i>&#8722;1&#125; &#215; &#123;0..<i>W</i>&#8722;1&#125; over 4 orientations &#123;0&#176;, 90&#176;, 180&#176;, 270&#176;&#125; (&#8804;48,000 actions), preserving each component&#8217;s native top or bottom copper side."
    )
    doc.add_paragraph(
        f"<b>Telescoping Reward and Soft Costs.</b> Let HPWL{sub('t')} denote partial bounding-box wirelength over all pads placed through step <i>t</i> (including pre-placed locked parts). Exact incremental &#916;HPWL{sub('t')} = HPWL{sub('t')} &#8722; HPWL{sub('t&#8722;1')} computes in <i>O</i>(deg(<i>v</i>{sub('t')})) and telescopes identically to HPWL{sub('final')}. Normalizing by each board&#8217;s expert mean step HPWL keeps returns <i>O</i>(1) across 3&#8211;677 parts:"
    )
    doc.add_equation(f"<i>c</i>{sub('hpwl,t')} = &#916;HPWL{sub('t')} / (HPWL{sub('expert')} / <i>N</i>{sub('placeable')}),", eq_num="1")
    doc.add_equation(f"<i>r</i>{sub('t')} = &#8722;<i>c</i>{sub('hpwl,t')} &#8722; <i>w</i>{sub('spr')} <i>c</i>{sub('spread,t')} &#8722; <i>w</i>{sub('t2')} <i>r</i>{sub('tier2,t')},", eq_num="2")
    doc.add_paragraph(
        f"with <i>w</i>{sub('spr')} = 0.1 (centroid-spread shaping) and <i>w</i>{sub('t2')} = 0.15 (Tier-2 shaping combining crystal 1.0, bulk cap 0.5, and diff-pair symmetry 1.0). Empty masks terminate with penalty &#8722;15.0. Four soft constraints&#8212;{tt('c_clearance')} (excess courtyard spacing above 1.1&#215; expert at 0.2 mm), {tt('c_decap')} (excess beyond 2.0 mm from nearest same-rail IC power pin, normalized by diagonal <i>D</i>{sub('B')}), {tt('c_protection')} (connector-to-protection excess + topological order penalty), and {tt('c_domain_sep')} (analog vs. power/RF hull overlap + intrusion)&#8212;use empirically tightened budgets (0.001, 0.04, 0.07, 0.18) with dual cap &#955;{sub('max')} = 2.5.",
        indent=0.0,
    )

    doc.add_subsection("3.2", "Domain Semantics, Locking, and Ordering")
    doc.add_paragraph(
        f"A deterministic semantic tagger ({tt('semantics.py')}, 1&#8211;3 ms/board) parses reference designators, values, footprints, netclasses, and Rust {tt('pcb_parser')} pin metadata into 14 roles (IC, regulator, RF module, connector, ESD/TVS, fuse, decap, bulk cap, crystal, inductor, LED/button, display, mechanical, passive) and 4 domains (digital, analog, power, RF) with confidence weights. For RF modules (ESP32, nRF, LoRa), it derives local pad-free antenna overhang zones and outward facing normals; on shared multi-IC power rails, it distributes decoupling links across ICs rather than collapsing all capacitors onto one IC.",
        indent=0.0,
    )
    doc.add_paragraph(
        f"<b>Mechanical Locking &amp; Parent-First Ordering.</b> Enclosure-fixed mounting holes, fiducials, displays, and external connectors lock at expert poses before step 0 (retaining &#8805;1 active part on tiny boards). Remaining parts follow a deterministic <i>parent-first</i> schedule over Union-Find functional clusters: (0) oversized unlocked macros (&gt;15% area); (1) protection parts attached to locked connectors; and (2) remaining clusters in descending area, pulling crystals, decaps, and bulk caps immediately after their parent so parent coordinates are always observable at child placement time (ordering controls <i>observability</i>, while Guard 5 rings enforce proximity)."
    )

    # SECTION 4
    doc.add_section("4", "SCPT-RL Architecture and Training")
    doc.add_paragraph("Figure 1 summarizes the SCPT-RL pipeline (4,865,306 total parameters; adding the &#916;HPWL residual adds 1,537 weights over the 4,863,769-parameter pre-potential model).", indent=0.0)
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

    doc.add_subsection("4.2", "Sparse Coupled Placement Transformer &amp; &#916;HPWL Residual")
    doc.add_paragraph(
        f"Rather than quadratic self-attention over all grid cells, {tt('SCPTPolicy')} (3.40M params) runs 4 layers of 8-head cross-attention [Vaswani et al., 2017]. Grid coordinates <b>x</b>{sub('q')} and placed coordinates <b>x</b>{sub('j')} are isotropically normalized into [&#8722;1, 1]{sup('2')} over legal cells and lifted via 8-band dyadic Fourier features [Tancik et al., 2020] &#947;(<b>x&#771;</b>) &#8712; &#8477;{sup('34')}. Queries <b>q</b>{sub('q')} = <b>W</b>{sub('Q')}[<b>z</b>{sub('*')}; &#947;(<b>x&#771;</b>{sub('q')})] attend <i>sparsely</i> over the <i>P</i> placed components coupled with 20-dim live pair features <b>f</b>{sub('pair')}(*, <i>j</i>) (14 geometric/netlist cues plus 6 semantic relationship flags: decap/bulk/protection/crystal partner, same domain, analog&#8211;noisy cue).",
        indent=0.0,
    )
    doc.add_paragraph(
        f"Three inductive biases preserve spatial scale and interconnect physics&#8212;each ablated in Table 5: (1) per-head squared-distance bias <i>b</i>{sub('h')}(<i>q,j</i>) = &#8722;&#945;{sub('h')}&#8214;<b>x&#771;</b>{sub('q')}&#8722;<b>x&#771;</b>{sub('j')}&#8214;{sub('2')}{sup('2')} with &#945;{sub('h')} = softplus(<i>u</i>{sub('h')}) log-spaced over [0.03, 1.0]; (2) a learnable null key/value slot (<b>k</b>{sub('&#8709;')}, <b>v</b>{sub('&#8709;')}) with bias <i>b</i>{sub('h,&#8709;')} preventing distant cells from placing 100% softmax mass on the nearest placed part; and (3) a <b>physics-informed exact &#916;HPWL potential</b> computing the board-size-invariant, <i>D</i>{sub('4')}-equivariant incremental wirelength map <i>h</i>(<i>r,q</i>) = clip((&#916;HPWL(<i>r,q</i>) &#8722; min &#916;HPWL)/<i>D</i>{sub('B')}, 0, 10) over legal actions, injected both into cell queries (<b>H</b>{sub('c')} &#8592; <b>H</b>{sub('c')} + <b>W</b>{sub('h')}<b>h</b>{sub('q')}, zero-initialized) and as a component-conditioned energy residual on the {tt('fp32')} logit head:"
    )
    doc.add_equation(
        f"&#8467;(<i>r, q</i>) = &#8467;{sub('attn')}(<i>r, q</i>) &#8722; softplus(<b>w</b>{sub('&#946;')}{sup('T')}<b>z</b>{sub('*')} + <i>b</i>{sub('&#946;')}) &#183; <i>h</i>(<i>r, q</i>),",
        eq_num="4",
    )
    doc.add_paragraph(
        "with illegal actions masked to &#8722;&#8734; and exact chunking along <i>L</i> (24,576-token budget on 16 GB T4 GPUs).",
        indent=0.0,
    )

    doc.add_subsection("4.3", "Hard Geometric and Guard 5 Parent-Ring Masking")
    doc.add_paragraph(
        f"Both BC and RL share Minkowski-sum invalid-action masking [Huang and Onta&#241;&#243;n, 2022] pruning illegal cells prior to softmax sampling:",
        indent=0.0,
    )
    doc.add_list_item("&#8226;", "<b>Guards 1&#8211;3 (Physical &amp; RF DRC):</b> (1) Board outline containment + 0.5 mm edge inset + 3.5 mm edge-I/O band for unlocked connectors; (2) same-side courtyard and pad-hull clearance + 2.0 mm HV&#8211;LV creepage separation; and (3) board/RF keep-out polygons plus outward antenna-overhang orientation filtering.")
    doc.add_list_item("&#8226;", "<b>Guard 5 (Parent-Anchored Proximity Rings):</b> Restricts decoupling caps (8.0 mm), crystals (10.0 mm), ESD/protection parts (14.0 mm), and differential-pair partners (12.0 mm) to radial bands around their already-placed parent during RL and inference.")
    doc.add_paragraph(
        f"To guarantee zero deadlocks by construction, {tt('courtyard_fallback')} relaxes deterministically if a mask empties: <b>T1</b> (full + 1&#215; ring) &#8594; <b>T1b</b> (2&#215; ring) &#8594; <b>T1c</b> (drop rings) &#8594; <b>T2</b> (keep-outs + courtyard&#8745;pad) &#8594; <b>T3</b> (courtyard&#8745;pad) &#8594; <b>T4</b> ({tt('pad_hull')} only). Exact per-board Tier 1&#8211;4 rates are audited in Table 6."
    )

    doc.add_subsection("4.4", f"<i>D</i>{sub('4')} BC and Permanent-Anchor PHR PPO-AL")
    doc.add_paragraph(
        f"<b>Phase 1 (<i>D</i>{sub('4')} BC).</b> 58 training boards augmented 8&#215; by <i>D</i>{sub('4')} (~29,392 steps), Gaussian smoothing (&#963; = 1.5 cells), 64 steps/board/epoch, AdamW [Loshchilov and Hutter, 2019] (lr = 3&#215;10{sup('&#8722;4')}, weight decay 10{sup('&#8722;4')}), val early stopping (patience 5) on exact unsmoothed NLL. The uniform baseline (9.17) is computed strictly over <i>legal</i> actions, (1/<i>M</i>)&#8721;ln|<i>A</i>{sub('legal')}|; on the 16.7% of native expert moves rejected by {tt('courtyard_fallback')}, {tt('BCDataset')} temporarily unmasks that single cell.",
        indent=0.0,
    )
    doc.add_paragraph(
        f"<b>Phase 2 (PHR PPO-AL + Permanent Anchor).</b> Clipped PPO [Schulman et al., 2017] + GAE [Schulman et al., 2016] (&#947;=0.99, &#955;{sub('GAE')}=0.95, &#949;=0.2, lr = 6&#215;10{sup('&#8722;5')}, target KL 0.015) with Powell&#8211;Hestenes&#8211;Rockafellar augmented Lagrangian [Rockafellar, 1973] and KL anchor (&#946;{sub('KL')} &#8712; &#123;0.02, 0.08&#125;) permanently locked to {tt('iter_000000.pt')}:"
    )
    doc.add_equation(
        f"<i>L</i>(&#952;) = &#8722;<i>L</i>{sub('R')}{sup('clip')} + &#8721;{sub('i=1')}{sup('4')} (&#963;/2)[max&#123;0, &#955;{sub('i')}/&#963;+&#981;{sub('c,i')}&#125;{sup('2')} &#8722; &#955;{sub('i')}{sup('2')}/&#963;{sup('2')}] + &#946;{sub('KL')}KL(&#960;{sub('&#952;')}&#8741;&#960;{sub('BC,0')}).",
        eq_num="5",
    )
    doc.add_paragraph(
        f"Five detached critics ({tt('ValueHeads')}, 335K params) consume mean-pooled embeddings + 4-dim progress/scale context so <i>O</i>(100) critic MSE spikes cannot corrupt {tt('HeteroPCBEncoder')}. Training runs in {tt('fp16')} with {tt('fp32')} logits while all validation, test, and wall-clock benchmarks execute strictly in {tt('fp32')}.",
        indent=0.0,
    )

    # SECTION 5
    doc.add_section("5", "Experimental Setup")
    doc.add_subsection("5.1", "Disjoint 78-Board Split and RL-PCB Circuits")
    doc.add_paragraph(
        f"We assemble 78 real KiCad boards enforcing <b>repository- and family-disjoint splits</b> ({tt('configs/kaggle_ijcai.yaml')}): (1) <b>58 Train</b> (5&#8211;207 parts, 42 repos); (2) <b>9 Val</b> (early stopping / {tt('best.pt')}); (3) <b>9 Held-Out Test</b> (4 Small 5&#8211;9 placeable, 3 Med 28&#8211;56, 2 Large 93&#8211;171); and (4) <b>2 OOD Mega-Boards</b> ({tt('ciaa_acc')}: 566/546; {tt('boatcontrol')}: 677/631, 2.7&#8211;3.3&#215; largest train board). Transparently, the 9 test boards came from an earlier 18-board held-out diagnostic split (and {tt('ciaa_acc')} informed pre-potential diagnostics), leaving {tt('boatcontrol')} strictly fresh. We also evaluate on RL-PCB&#8217;s <b>7 unseen KiCad circuits</b> [Vassallo and Bajada, 2024] (excluding 2 training circuits: {tt('PModBoard')}, {tt('bistable_oscillator')}).",
        indent=0.0,
    )

    doc.add_subsection("5.2", "External Baselines Under Identical Hard Masks")
    doc.add_paragraph(
        f"Every method executes inside the identical 6-tier {tt('courtyard_fallback')} + Guard 5 mask, locked-part fixture, and evaluation harness ({tt('scripts/eval_baselines.py')}); note that neural inference runs on a Tesla T4 GPU ({tt('fp32')}) while Greedy and SA run on CPU:",
        indent=0.0,
    )
    doc.add_list_item("&#8226;", f"<b>Native Expert &amp; Expert-Legalized:</b> Native KiCad layouts serve as 1.00&#215; reference (27.77 mm{sup('2')} total courtyard overlap on Test+OOD, of which 1.16 mm{sup('2')} is pre-existing overlap among mechanically locked parts on {tt('ethersweep')} 5.14 mm{sup('2')} and {tt('boatcontrol')} 7.57 mm{sup('2')}, and 26.61 mm{sup('2')} is placed-part overlap). <b>Expert-Legalized</b> snaps rejected expert moves to the nearest legal cell, yielding 0.00 mm{sup('2')} placed-part overlap.")
    doc.add_list_item("&#8226;", f"<b>Random-Legal (3 seeds):</b> Uniformly samples legal actions along &#960;{sub('ord')}.")
    doc.add_list_item("&#8226;", f"<b>Greedy Constructive Baselines (CPU):</b> <b>Greedy &#916;HPWL</b> minimizes exact immediate &#916;HPWL{sub('t')} along &#960;{sub('ord')} under the identical mask; <b>Greedy-Shaped</b> minimizes the <i>exact same</i> normalized CMDP step objective as SCPT-RL (<i>c</i>{sub('hpwl')} + 0.1<i>c</i>{sub('spread')} + 0.15<i>r</i>{sub('tier2')} + <i>c</i>{sub('decap')} + <i>c</i>{sub('protection')} + <i>c</i>{sub('domain_sep')}), providing a strictly fair multi-objective greedy control.")
    doc.add_list_item("&#8226;", f"<b>Simulated Annealing under {tt('courtyard_fallback')} (3 seeds):</b> Python loop calling Rust {tt('pcb_parser')} masks per proposal from random-legal start, applying single-part relocation+rotation moves with geometric cooling (<i>T</i>{sub('0')} = 0.05 HPWL{sub('exp')} &#8594; 10{sup('&#8722;4')} HPWL{sub('exp')}). <b>SA-matched</b> matches SCPT-RL&#8217;s <i>per-board</i> wall-clock (0.05 s on 5 parts to 59.6 s on 631 parts; mean 10.47 s); <b>SA-10&#215;</b> uses 10&#215; per-board budget.")
    doc.add_list_item("&#8226;", f"<b>SCPT-RL Variants:</b> <b>SCPT-RL (+Pot., 3s)</b> trains the full architecture with the &#916;HPWL potential across <b>3 seeds (42, 123, 456)</b> for 250 PPO iters (&#946;{sub('KL')}=0.02, {tt('fp16')} train / {tt('fp32')} eval); <b>SCPT-RL (+Pot., &#946;=0.08, 2s)</b> evaluates stronger KL anchoring (150 iters); and <b>SCPT-RL (&#8722;Pot., 2s)</b> runs the pre-potential attention policy for 1,000 iters (matching ablation 09 at 150 iters).")

    doc.add_subsection("5.3", "Metrics, Common-Net Routing, and Paired Uncertainty")
    doc.add_paragraph(
        f"We report stratified geometric-mean HPWL ratio to native expert alongside <b>paired per-board bootstrap 95% CIs</b> (5,000 resamples of HPWL(<i>A,b</i>)/HPWL(<i>B,b</i>), eliminating board-difficulty variance), measured CUDA-synchronized wall-clock (s/board) vs. <i>N</i>, exact Tier 1&#8211;4 fallback firing rates, and post-placement routing via deterministic {tt('pcb_router')} (seeded A* rip-up-and-reroute, 4 iterations, &#8804;250 parts) strictly over <b>commonly completed nets</b> (routed(method) &#8745; routed(expert)).",
        indent=0.0,
    )

    # TABLE 2: Main Benchmark
    doc.add_table(
        caption=f"<b>Table 2:</b> Stratified greedy {tt('fp32')} HPWL ratio to native expert (&#8595;, geomean) on held-out <b>Test (9) + OOD (2)</b>, placed-part courtyard overlap (mm{sup('2', 5400)}, excluding constant 1.16 mm{sup('2', 5400)} locked-part overlap), and mean wall-clock time (s/board).",
        headers=["Method", "Test (9)", "Med.", "Large", "OOD (2)", "Pl. Ov.", "Time"],
        col_widths=[74.0, 28.0, 26.0, 27.0, 30.0, 28.0, 30.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["Expert (native)", "1.00&#215;", "1.00&#215;", "1.00&#215;", "1.00&#215;", "26.61", "&#8211;"],
            ["Expert (legal.)", "1.02&#215;", "1.03&#215;", "1.07&#215;", "1.08&#215;", "0.00", "0.96"],
            ["Random-Legal (3s)", "1.71&#215;", "2.26&#215;", "2.32&#215;", "3.12&#215;", "0.00", "0.98"],
            ["<b>Greedy &#916;HPWL</b>", "<b>0.63&#215;</b>", "<b>0.80&#215;</b>", "<b>0.89&#215;</b>", "1.17&#215;", "<b>0.00</b>", "<b>1.38</b>"],
            ["Greedy-Shaped", "0.65&#215;", "0.83&#215;", "0.93&#215;", "1.29&#215;", "<b>0.00</b>", "1.58"],
            ["SA-matched (3s)", "1.00&#215;", "1.29&#215;", "1.54&#215;", "2.35&#215;", "0.00", "10.47"],
            ["SA-10&#215; (3s)", "0.70&#215;", "0.92&#215;", "1.04&#215;", "1.41&#215;", "0.00", "104.67"],
            "---",
            [f"SCPT-RL (&#8722;Pot., 2s){sup('&#8224;', 5600)}", "1.14&#215;", "1.61&#215;", "1.49&#215;", "2.20&#215;", "0.00", "9.75"],
            ["<b>SCPT-RL (+Pot., 3s)</b>", "<b>0.74&#215;</b>", "0.97&#215;", "1.06&#215;", "1.24&#215;", "<b>0.00</b>", "10.39"],
            ["SCPT-RL (+Pot., &#946;.08)", "0.78&#215;", "1.16&#215;", "1.06&#215;", "<b>1.15&#215;</b>", "<b>0.00</b>", "10.01"],
        ],
        footnote=(
            f"Marginal 95% CIs on Test (9): Greedy [0.48, 0.80], Greedy-Shaped [0.49, 0.84], SA-10&#215; [0.52, 0.91], SCPT-RL (+Pot., 3s) [0.63, 0.87] (OOD [1.08, 1.41]), SA-matched [0.76, 1.28]. "
            f"Paired ratios (11 boards): SCPT/SA-matched 0.701 [0.620, 0.779] (11/11), SCPT/SA-10&#215; 1.024 [0.959, 1.093], SCPT/Greedy-Shaped 1.111 [1.024, 1.201]. "
            f"{sup('&#8224;', 5600)}1,000-iter best (1.45&#215; final)."
        ),
        font_size=7.0,
    )

    # SECTION 6
    doc.add_section("6", "Results")
    doc.add_subsection("6.1", "Main Benchmark, Legality Audit, and Wall-Clock Scaling")
    doc.add_paragraph(
        "Table 2 and Figures 2&#8211;3 report the full benchmark across held-out Test (9) and OOD Mega (2). Four findings stand out:",
        indent=0.0,
    )
    doc.add_list_item("1.", f"<b>Physics-Informed Residual Unlocks Scale Generalization:</b> Pure cross-attention without the &#916;HPWL residual (SCPT-RL (&#8722;Pot.)) achieves 1.14&#215; Test [0.93, 1.37] and 2.20&#215; OOD Mega (degrading to 1.45&#215; Test / 2.72&#215; OOD by iter 1,000). Injecting the exact normalized &#916;HPWL energy residual (SCPT-RL (+Pot., 3s), 250 iters) slashes Test HPWL to <b>0.74&#215;</b> [0.63, 0.87] across seeds (0.77/0.71/0.74&#215;; 0.50&#215; Small, 0.97&#215; Med, 1.06&#215; Large) and cuts OOD Mega nearly in half to <b>1.24&#215;</b> [1.08, 1.41] (1.10&#215; [s123: 0.94&#215;] on 546-part {tt('ciaa_acc')}, <b>1.40&#215;</b> on 631-part {tt('boatcontrol')}), with &#946;{sub('KL')}=0.08 reaching <b>1.15&#215;</b> OOD (0.98&#215; {tt('ciaa_acc')}, <b>1.34&#215;</b> {tt('boatcontrol')}).")
    doc.add_list_item("2.", f"<b>Paired Win Over SA-Matched (11/11 Boards) and 10.1&#215; Speedup Over SA-10&#215;:</b> At matched per-board wall-clock (mean 10.39 s GPU vs. 10.47 s CPU), 3-seed SCPT-RL (+Pot.) beats SA-matched on <b>11/11 boards</b> (paired ratio <b>0.701</b> [0.620, 0.779]; Test-only 0.746 [0.677, 0.811], 9/9). Against SA-10&#215; (104.67 s/board; 595.4 s on {tt('boatcontrol')}), SCPT-RL (+Pot., 3s) ties statistically across all 11 boards (paired ratio 1.024 [0.959, 1.093]) and beats SA-10&#215; on OOD Mega (1.24&#215; vs. 1.41&#215;) at <b>10.1&#215;</b> lower wall-clock.")
    doc.add_list_item("3.", f"<b>Greedy Baselines Beat RL on In-Distribution Wirelength, While Myopic Shaping Degrades OOD:</b> Under our identical parent-first ordering and 6-tier + Guard 5 mask, CPU Greedy achieves <b>0.63&#215;</b> (1.38 s) and cost-aware Greedy-Shaped achieves 0.65&#215; (1.58 s, paired SCPT/Greedy-Shaped 1.147 [1.078, 1.231] on Test; 0.83&#8211;0.87&#215; vs. SCPT 1.01&#215; on the 5 Med+Large boards). Crucially, however, adding myopic step costs degrades Greedy on OOD mega-boards (1.17&#215; &#8594; 1.29&#215;; {tt('boatcontrol')} spikes to 1.71&#215;), where 3-seed SCPT-RL (1.24&#215;; {tt('boatcontrol')} 1.40&#215;) and &#946;{sub('KL')}=0.08 (1.15&#215;; {tt('boatcontrol')} 1.34&#215;) outperform it.")
    doc.add_list_item("4.", f"<b>Zero Placed-Part Overlap &amp; 0.00% Tier-4 Fallback:</b> Every legal method attains 0.00 mm{sup('2')} placed-part overlap across all 11 boards (the constant 1.16 mm{sup('2')} raw overlap stems strictly from pre-existing locked-part intersections on {tt('ethersweep')} 5.14 mm{sup('2')} and {tt('boatcontrol')} 7.57 mm{sup('2')}). Across 4,779 Test+OOD steps, Tier-4 {tt('pad_hull')} fallback fires <b>0.00%</b> of the time (Table 6).")

    doc.add_subsection("6.2", "Common-Net Routing and Unseen RL-PCB Circuits")
    doc.add_paragraph(
        f"Table 3 and Figure 3(c) report deterministic {tt('pcb_router')} metrics strictly over <b>commonly completed nets</b> on Test (9) plus the <b>7 strictly unseen RL-PCB circuits</b>. On Test (9), 3-seed SCPT-RL (+Pot.) achieves 97.5% completion, <b>0.76&#215;</b> [0.64, 0.89] common-net routed WL (beating SA-matched 1.02&#215; and Expert-Legalized 0.98&#215;, matching SA-10&#215; 0.74&#215;), and 1.54&#215; vias (150-iter 2s: 0.73&#215; WL / 1.21&#215; vias). On the <b>7 strictly unseen RL-PCB circuits</b> (100% completion, 0.00 mm{sup('2')} overlap, 100% Tier-1), 3-seed SCPT-RL (+Pot.) reaches <b>0.47&#215;</b> [0.43, 0.51] HPWL and <b>0.47&#215;</b> [0.41, 0.53] common-net routed WL in 0.071 s warm&#8212;yielding a <b>13.9% routed-WL / 15.2% HPWL reduction</b> over per-board time-matched SA-matched (0.54&#215; routed WL, beating it on <b>7/7 circuits</b>, paired ratio 0.848 [0.769, 0.929]), while SA-10&#215; reaches 0.41&#215;, Greedy-Shaped 0.38&#215;, and Greedy 0.35&#215;. For literature context, Vassallo &amp; Bajada [2024] reported <b>17.4% (TD3)</b> and <b>21.1% (SAC)</b> average post-routing WL reductions over SA-PCB on unseen compact circuits using soft overlap penalties and {tt('PcbRouter')}; direct cross-paper ratios are not strictly comparable because our protocol enforces zero courtyard overlap under hard masks and benchmarks against per-board time-matched masked SA.",
        indent=0.0,
    )

    doc.add_table(
        caption=f"<b>Table 3:</b> Deterministic {tt('pcb_router')} common-net routed WL, common-net vias, and raw completion on Test (9) + unseen RL-PCB circuits (7 boards, 100% completion across all methods).",
        headers=["Method", "Comp.%", "Com. WL", "Com. Via", "RL-PCB (7)"],
        col_widths=[73.0, 38.0, 44.0, 44.0, 44.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["Expert (native)", "98.3%", "1.00&#215;", "1.00&#215;", "1.00&#215;"],
            ["Expert (legal.)", "98.2%", "0.98&#215;", "1.47&#215;", "0.98&#215;"],
            ["Random-Legal (3s)", "97.8%", "1.59&#215;", "2.85&#215;", "&#8211;"],
            ["<b>Greedy &#916;HPWL</b>", "97.9%", "<b>0.64&#215;</b>", "<b>1.06&#215;</b>", "<b>0.35&#215;</b>"],
            ["Greedy-Shaped", "98.2%", "0.69&#215;", "1.55&#215;", "0.38&#215;"],
            ["SA-matched (3s)", "98.6%", "1.02&#215;", "2.17&#215;", "0.54&#215;"],
            ["SA-10&#215; (3s)", "98.2%", "0.74&#215;", "1.31&#215;", "0.41&#215;"],
            "---",
            ["SCPT-RL (&#8722;Pot., 2s)", "98.4%", "1.10&#215;", "1.98&#215;", "0.72&#215;"],
            ["<b>SCPT-RL (+Pot., 3s)</b>", "97.5%", "<b>0.76&#215;</b>", "1.54&#215;", "<b>0.47&#215;</b>"],
            ["SCPT-RL (+Pot., &#946;.08)", "98.1%", "0.79&#215;", "<b>1.39&#215;</b>", "&#8211;"],
        ],
        footnote="RL-PCB (7) reports common-net routed WL/expert (100% completion). SCPT-RL beats SA-matched by 13.9% routed WL (15.2% HPWL, 7/7 circuits) at matched time; Vassallo &amp; Bajada [2024] reported 17.4% (TD3) / 21.1% (SAC) vs. SA-PCB under soft overlap.",
        font_size=7.0,
    )

    doc.add_subsection("6.3", "Calibrated 10-Rule Scorecard Across All Methods")
    doc.add_paragraph(
        "Applying our pre-hoc calibration criterion (excluding rules where native expert violation rate exceeds 0.40: orientation inconsistency 0.63 and protection-order violation 0.47), Table 4 compares all methods&#8212;including the strictly fair <b>Greedy-Shaped</b> control&#8212;with exact board counts <i>n</i>. Hard-masked physical rules hold at 0.00 by construction. Comparing SCPT-RL (+Pot., 3s) against true mask-off No G5 (01) shows Guard 5 rings strictly dominate soft PHR penalties on every electrical rule (decap 1.54&#215;&#8594;1.29&#215;, crystal 1.66&#215;&#8594;0.87&#215;, diff-pair 2.15&#215;&#8594;0.90&#215;, protection 1.91&#215;&#8594;1.36&#215;). Crucially, giving Greedy the exact same CMDP costs (<b>Greedy-Shaped</b>) reveals a sharp split: Greedy-Shaped beats SCPT-RL on myopic per-step rules (domain intrusion <b>0.72&#215;</b>, decap <b>0.79&#215;</b>, bulk cap <b>0.27&#215;</b>, crystal <b>0.57&#215;</b>), whereas SCPT-RL retains advantages on global hull overlap (<b>1.08&#8211;1.15&#215;</b> vs. 1.23&#215;, <i>n</i>=4), diff-pair asymmetry (<b>0.90&#215;</b> vs. 1.31&#215;, <i>n</i>=5), protection (1.36&#215; vs. 1.38&#215;, <i>n</i>=1), and 631-part OOD HPWL (1.40&#215; vs. 1.71&#215;), while Greedy-Shaped&#8217;s vias inflate to 1.55&#215; (matching SCPT-RL 1.54&#215;).",
        indent=0.0,
    )

    doc.add_table(
        caption="<b>Table 4:</b> Calibrated 10-rule scorecard (policy &#247; expert mean, &#8595;, with board count <i>n</i>) on Test+OOD (11 boards). Grd-Shp minimizes exact CMDP step cost; No G5 disables Guard 5 rings.",
        headers=["Calibrated Rule (<i>n</i>)", "Greedy", "Grd-Shp", "No G5", "(+Pot.,3s)", "(&#946;.08)"],
        col_widths=[83.0, 29.0, 33.0, 30.0, 38.0, 30.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["Edge clr. / keep-out / HV", "0.00", "0.00", "0.00", "<b>0.00</b>", "<b>0.00</b>"],
            ["Mech. enclosure pose", "0.00", "0.00", "0.00", "<b>0.00</b>", "<b>0.00</b>"],
            ["Edge-IO dist. (8)", "1.09&#215;", "1.07&#215;", "1.04&#215;", "1.05&#215;", "<b>1.02&#215;</b>"],
            ["Prot. &#8594; conn. (1)", "1.56&#215;", "1.38&#215;", "1.91&#215;", "<b>1.36&#215;</b>", "1.72&#215;"],
            ["Bulk cap &#8594; reg. (5)", "0.91&#215;", "<b>0.27&#215;</b>", "1.37&#215;", "1.31&#215;", "1.57&#215;"],
            ["<b>Dom. hull ov. (4)</b>", "1.34&#215;", "1.23&#215;", "1.43&#215;", "1.15&#215;", "<b>1.08&#215;</b>"],
            ["Dom. intrusion (4)", "1.30&#215;", "<b>0.72&#215;</b>", "1.42&#215;", "1.10&#215;", "1.04&#215;"],
            ["Decap &#8594; IC pin (6)", "1.04&#215;", "<b>0.79&#215;</b>", "1.54&#215;", f"1.29&#215;{sup('*', 5600)}", "1.57&#215;"],
            ["Crystal &#8594; IC (5)", "0.76&#215;", "<b>0.57&#215;</b>", "1.66&#215;", "0.87&#215;", "1.14&#215;"],
            ["<b>Diff-pair asym. (5)</b>", "<b>0.87&#215;</b>", "1.31&#215;", "2.15&#215;", "0.90&#215;", "1.34&#215;"],
        ],
        footnote=f"{sup('*', 5600)}150-iter Full (+Pot.): 1.01&#215; decap. SA-10&#215;: dom. hull 1.33&#215;, intr. 1.24&#215;, decap 1.28&#215;, prot. 1.61&#215;, bulk 2.60&#215;.",
        font_size=7.0,
    )

    doc.add_subsection("6.4", "Eight Controlled 2-Seed Ablations (9-Variant Matrix)")
    doc.add_paragraph(
        "Table 5 and Figure 3(b) summarize all 8 retrained 2-seed ablations against the Full baseline (9 variants total, 150 PPO iters each):",
        indent=0.0,
    )
    doc.add_list_item("&#8226;", "<b>Exact &#916;HPWL Potential (09) Is Essential:</b> Removing Eq. (4) causes the single largest collapse: Test HPWL degrades 0.73&#215; &#8594; <b>1.15&#215;</b> (+0.42&#215;), OOD Mega 1.23&#215; &#8594; <b>2.22&#215;</b> (+0.99&#215;), common-net WL 0.73&#215; &#8594; 1.10&#215;, vias 1.21&#215; &#8594; 1.95&#215;, and diff-pair 1.25&#215; &#8594; 2.63&#215;.")
    doc.add_list_item("&#8226;", f"<b>Guard 5 Hard Rings Beat Soft PHR Penalties on Identical Rules (01):</b> Evaluating ablation 01 under its true mask-off config ({tt('enforce_parent_rings=false')}, 100.0% Tier-1) causes the <i>second largest</i> collapse across every metric (paired SCPT/01 ratio <b>0.691</b> [0.621, 0.757], winning <b>11/11 boards</b>): Test HPWL regresses 0.73&#215; &#8594; <b>1.04&#215;</b>, OOD 1.23&#215; &#8594; <b>2.09&#215;</b>, vias 1.21&#215; &#8594; <b>2.08&#215;</b>, decap 1.01&#215; &#8594; <b>1.54&#215;</b>, crystal 0.84&#215; &#8594; <b>1.66&#215;</b>, and diff-pair 1.25&#215; &#8594; <b>2.15&#215;</b>.")
    doc.add_list_item("&#8226;", f"<b>Augmentation, Pair Features, Distance Bias, &amp; Via Stabilizers:</b> Removing 8&#215; <i>D</i>{sub('4')} (07) worsens Test (0.79&#215;), OOD (1.36&#215;), and vias (<b>1.63&#215;</b>). Removing pair features (08) inflates vias to <b>1.60&#215;</b>. Removing distance bias (06) degrades OOD to <b>1.43&#215;</b> and decap to <b>1.81&#215;</b>. Candidly, removing GNN (04: 0.72&#215;) or null slot (05: 0.71&#215;) yields no HPWL degradation once Eq. (4) is active; their measured benefit is strictly in common-net via stability (1.21&#215; &#8594; 1.42&#215;).")
    doc.add_list_item("&#8226;", f"<b>KL Anchoring Trade-Off (02 vs. 03):</b> Increasing &#946;{sub('KL')} (0.02 &#8594; 0.08) trades modest Test HPWL (0.73&#215; &#8594; 0.78&#215;) for lower domain overlap (1.08&#215;/1.04&#215;) and best OOD Mega HPWL (<b>1.15&#215;</b>, {tt('boatcontrol')} <b>1.34&#215;</b>).")

    doc.add_table(
        caption="<b>Table 5:</b> Controlled 2-seed ablation matrix (150 PPO iters, seeds 42 &amp; 123) on Test (9) HPWL, OOD Mega (2), common-net routed WL/vias, and decap ratio.",
        headers=["Variant (2 seeds)", "Test (9)", "OOD (2)", "cWL", "cVia", "Decap"],
        col_widths=[90.0, 31.0, 32.0, 30.0, 30.0, 30.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["<b>Full (+Pot., &#946;=0.02)</b>", "0.73&#215;", "1.23&#215;", "0.73&#215;", "1.21&#215;", "<b>1.01&#215;</b>"],
            "---",
            ["<b>01 No Guard 5 (soft, off)</b>", "<b>1.04&#215;</b>", "<b>2.09&#215;</b>", "<b>0.97&#215;</b>", "<b>2.08&#215;</b>", "<b>1.54&#215;</b>"],
            ["03 Stronger KL (&#946;=0.08)", "0.78&#215;", "<b>1.15&#215;</b>", "0.79&#215;", "1.39&#215;", "1.57&#215;"],
            "---",
            ["04 No GNN (layers=0)", "0.72&#215;", "1.29&#215;", "0.71&#215;", "1.42&#215;", "1.12&#215;"],
            ["05 No null context slot", "0.71&#215;", "1.18&#215;", "0.74&#215;", "1.42&#215;", "1.23&#215;"],
            ["06 No distance bias", "0.71&#215;", "1.43&#215;", "0.72&#215;", "1.37&#215;", "1.81&#215;"],
            [f"07 No <i>D</i>{sub('4', 5800)} aug.", "0.79&#215;", "1.36&#215;", "0.80&#215;", "1.63&#215;", "1.02&#215;"],
            ["08 No pair features", "0.76&#215;", "1.21&#215;", "0.75&#215;", "1.60&#215;", "1.27&#215;"],
            ["<b>09 No &#916;HPWL potential</b>", "<b>1.15&#215;</b>", "<b>2.22&#215;</b>", "<b>1.10&#215;</b>", "<b>1.95&#215;</b>", "1.18&#215;"],
        ],
        font_size=7.0,
    )

    # SECTION 7
    doc.add_section("7", "Discussion and Limitations")
    doc.add_paragraph(
        f"<b>Why Greedy Baselines Beat RL In-Distribution&#8212;and Where Myopic Shaping Breaks Down.</b> Evaluating both Greedy (0.63&#215;, 1.38 s) and cost-aware Greedy-Shaped (0.65&#215;, 1.58 s) under our exact mask and parent-first ordering yields our central empirical lesson: <b>parent-first ordering + 6-tier/Guard 5 masking + exact 1-step costs already solve most in-distribution wirelength and myopic rule objectives</b> (with Greedy-Shaped reaching 0.72&#215; intrusion, 0.79&#215; decap, 0.27&#215; bulk cap, and 0.57&#215; crystal). Four mechanisms keep SCPT-RL (+Pot.) (0.74&#215;) behind Greedy on in-distribution HPWL: (1) BC pretraining initializes &#946; from human layouts (~1.59&#215; longer than Greedy) with &#963;=1.5-cell smoothing; (2) diagonal normalization compresses near-optimal logit gaps to <i>O</i>(0.02&#946;); (3) permanent KL anchoring resists sharpening &#946; beyond &#960;{sub('BC,0')}; and (4) PPO trades raw HPWL for global multi-objective stability. Conversely, myopic shaping exhibits clear side effects: Greedy-Shaped inflates common-net vias (1.06&#215; &#8594; 1.55&#215;), degrades diff-pair asymmetry (0.87&#215; &#8594; 1.31&#215; vs. SCPT 0.90&#215;), leaves larger domain hull overlap (1.23&#215; vs. SCPT 1.08&#8211;1.15&#215;), and regresses on strictly fresh 631-part {tt('boatcontrol')} (1.71&#215; vs. SCPT 1.40&#215; / &#946;.08 1.34&#215;).",
        indent=0.0,
    )
    doc.add_paragraph(
        f"<b>Mask Relaxation Audit and Scale Behavior.</b> Figure 5 shows the pre-potential diagnostic layouts on {tt('gw')} and {tt('ciaa_acc')} where hard masking eliminated native overlap (48/16 mm{sup('2')} &#8594; 0 mm{sup('2')}) while off-center drift (1.70&#215;) motivated Eq. (4). Table 6 audits exact Tier 1&#8211;4 firing across all 4,779 Test+OOD steps: Tier 1 holds on 100.0% of Test and {tt('ciaa_acc')} steps and 94.24% of {tt('boatcontrol')}, with only minor Guard 5 ring relaxations (T1b/T1c) and <b>0.00% Tier-2/3/4 fallback</b>."
    )
    doc.add_table(
        caption=f"<b>Table 6:</b> Measured {tt('courtyard_fallback')} + Guard 5 step firing rates (%) for 3-seed SCPT-RL (+Pot.) across Test (1,248 steps), {tt('ciaa_acc')} (1,638), and {tt('boatcontrol')} (1,893).",
        headers=["Tier", "Active Constraints", "Test", "ciaa", "boat"],
        col_widths=[25.0, 125.0, 31.0, 31.0, 31.0],
        aligns=[ALIGN_LEFT, ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["<b>T1</b>", "Full DRC + 1&#215; Guard 5 rings", "100.00", "100.00", "94.24"],
            ["<b>T1b</b>", "Full DRC + 2&#215; Guard 5 rings", "0.00", "0.00", "4.07"],
            ["<b>T1c</b>", "Full DRC (rings relaxed)", "0.00", "0.00", "1.69"],
            ["<b>T2</b>", "Keep-outs + courtyard &#8745; pad", "0.00", "0.00", "0.00"],
            ["<b>T3</b>", "Courtyard &#8745; pad only", "0.00", "0.00", "0.00"],
            ["<b>T4</b>", f"{tt_sm('pad_hull')} fallback (0 deadlocks)", "<b>0.00</b>", "<b>0.00</b>", "<b>0.00</b>"],
        ],
        font_size=7.05,
    )
    doc.add_paragraph(
        f"<b>Limitations.</b> Five limitations bound our claims: (1) the 9 test boards and {tt('ciaa_acc')} came from an earlier held-out diagnostic pool ({tt('boatcontrol')} is strictly fresh), so evaluation on brand-new external repos is needed; (2) neural inference runs on GPU while Greedy/SA run on CPU; (3) component ablations (01&#8211;09) use 2 seeds at 150 iters, and RL-PCB&#8217;s TD3/SAC agent was compared via its published 17.4%/21.1% gains rather than re-executed under our mask; (4) {tt('pcb_router')} caps at &#8804;250 parts (leaving 500+-part routed WL and native KiCad DRC unverified), and discrete 4-orientation grids exclude arbitrary angles; and (5) HPWL &lt;1.0&#215; does not capture all expert manufacturability trade-offs, motivating congestion- and DRC-aware RL rewards."
    )

    # SECTION 8
    doc.add_section("8", "Conclusion")
    doc.add_paragraph(
        f"We presented <b>SCPT-RL</b>, a constructive Sparse Coupled Placement Transformer with 6-tier courtyard and Guard 5 parent-ring masking for multi-domain KiCad PCB placement. Across 78 KiCad boards (3&#8211;677 parts) and 7 unseen RL-PCB circuits under identical masks, 3-seed SCPT-RL reaches 0.74&#215; Test HPWL, 0.76&#215; routed WL, 1.24&#215; OOD HPWL, 0.47&#215; RL-PCB routed WL, zero placed-part overlap, and 0.00% Tier-4 fallback&#8212;beating per-board time-matched SA on 11/11 KiCad boards (0.701 [0.620, 0.779]) and 7/7 RL-PCB circuits (0.848 [0.769, 0.929]) while matching SA-10&#215; at 10.1&#215; speedup. Ablations confirm the &#916;HPWL residual (+0.42&#215;/+0.99&#215;) and show Guard 5 hard rings beat soft PHR penalties on identical rules (11/11 boards, 0.691 [0.621, 0.757]). Equally, our baseline audit proves that parent-first ordering and hard masking enable 1.38&#8211;1.58 s CPU greedy baselines (HPWL-only and cost-shaped) to dominate in-distribution wirelength (0.63&#8211;0.65&#215;) and myopic step rules, while SCPT-RL avoids myopic OOD degradation on 631-part {tt('boatcontrol')} (1.40&#215; vs. 1.71&#215;)&#8212;pointing future RL toward non-myopic congestion and multi-domain routing objectives. Code and configs will be released upon publication.",
        indent=0.0,
    )

    print(f"=== FINAL MAIN BODY ENDED ON PAGE {doc.page_num}, COL {doc.col}, Y={doc.y:.1f} / {Y_BOTTOM:.1f} ({(doc.y-doc.col_top_y)/(Y_BOTTOM-doc.col_top_y)*100:.1f}% of col) ===")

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
        "[Schlichtkrull et al., 2018] Michael Schlichtkrull, Thomas N. Kipf, Peter Bloem, Rianne van den Berg, Ivan Titov, and Max Welling. Modeling relational data with graph convolutional networks. In <i>ESWC</i>, 2018.",
        "[Schulman et al., 2016] John Schulman, Philipp Moritz, Sergey Levine, Michael I. Jordan, and Pieter Abbeel. High-dimensional continuous control using generalized advantage estimation. In <i>ICLR</i>, 2016.",
        "[Schulman et al., 2017] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. <i>arXiv:1707.06347</i>, 2017.",
        "[Skalse et al., 2022] Joar Skalse, Nikolaus H. R. Howe, Dmitrii Krasheninnikov, and David Krueger. Defining and characterizing reward hacking. In <i>NeurIPS</i>, 2022.",
        "[Stooke et al., 2020] Adam Stooke, Joshua Achiam, and Pieter Abbeel. Responsive safety in reinforcement learning by PID Lagrangian methods. In <i>ICML</i>, 2020.",
        "[Tancik et al., 2020] Matthew Tancik, Pratul P. Srinivasan, Ben Mildenhall, Sara Fridovich-Keil, Nithin Raghavan, Utkarsh Singhal, Ravi Ramamoorthi, Jonathan T. Barron, and Ren Ng. Fourier features let networks learn high frequency functions in low dimensional domains. In <i>NeurIPS</i>, 2020.",
        "[Vassallo and Bajada, 2024] Luke Vassallo and Josef Bajada. Learning circuit placement techniques through reinforcement learning with adaptive rewards. In <i>DATE</i>, 2024.",
        "[Vaswani et al., 2017] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, &#321;ukasz Kaiser, and Illia Polosukhin. Attention is all you need. In <i>NeurIPS</i>, 2017.",
    ]
    for r in refs:
        doc.add_paragraph(r, indent=0.0, font="Liberation Serif, 8.7", spacing=-0.75, space_after=2.6)

    # APPENDIX
    doc.new_page()
    doc.add_section("A", "Hyperparameters and Reproducibility")
    doc.add_paragraph(
        f"Table A1 documents {tt('configs/kaggle_ijcai.yaml')} (4,865,306 params, T4 {tt('fp16')} train / strict {tt('fp32')} logits &amp; eval).",
        indent=0.0,
    )
    doc.add_table(
        caption=f"<b>Table A1:</b> SCPT-RL master configuration ({tt('configs/kaggle_ijcai.yaml')}).",
        headers=["Parameter", "Value"],
        col_widths=[80.0, 163.0],
        aligns=[ALIGN_LEFT, ALIGN_LEFT],
        rows=[
            ["Model (4.87M params)", "<i>d</i>=256; 2 GNN MP; 4&#215;8 cross-attn; 4 rots"],
            ["&#916;HPWL residual", f"{tt_sm('use_hpwl_potential=true')}, &#946;{sub('0', 5800)}=softplus(0.5)"],
            ["Splits (78 boards)", "58 train | 9 val | 9 test | 2 OOD (566, 677)"],
            ["Guard 5 rings (mm)", "decap 8.0, xtal 10.0, prot 14.0, diff-pair 12.0"],
            ["BC warm-start", f"8&#215; <i>D</i>{sub('4', 5800)}, &#963;=1.5, AdamW 3&#215;10{sup('&#8722;4', 5800)}, pat. 5"],
            ["PPO-AL", f"lr=6&#215;10{sup('&#8722;5', 5800)}, {tt_sm('fp16')} train / {tt_sm('fp32')} eval; 250i (3s) / 150i (abl.)"],
            ["Anchoring", "&#946; &#8712; &#123;0.02, 0.08&#125; (iter-0 locked)"],
            ["Tightened budgets", "clr 0.001, decap 0.04, prot 0.07, dom 0.18"],
        ],
        font_size=7.4,
    )

    doc.add_section("B", "Per-Board Test + OOD Results &amp; Tier 4 Audit")
    doc.add_paragraph(
        "Table A2 reports per-board HPWL ratios to native expert on all 9 held-out Test and 2 OOD Mega boards alongside Tier-4 fallback counts (0 across every board).",
        indent=0.0,
    )
    doc.add_table(
        caption="<b>Table A2:</b> Per-board held-out Test (9) + OOD (2) HPWL/expert ratios (<i>N</i> = placeable parts) and Tier-4 fallback steps.",
        headers=["Board", "<i>N</i>", "Greedy", "Grd-Shp", "SA-10&#215;", "(+Pot.,3s)", "T4"],
        col_widths=[72.0, 20.0, 29.0, 32.0, 32.0, 38.0, 20.0],
        aligns=[ALIGN_LEFT, ALIGN_RIGHT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            [tt_sm("tc_logger_max232"), "5", "0.36&#215;", "0.36&#215;", "0.40&#215;", "0.37&#215;", "0"],
            [tt_sm("tc_logger_silabs"), "8", "0.47&#215;", "0.48&#215;", "0.44&#215;", "0.54&#215;", "0"],
            [tt_sm("voltage_dl_afe"), "9", "0.41&#215;", "0.41&#215;", "0.40&#215;", "0.46&#215;", "0"],
            [tt_sm("MOD-RTC2_Rev_A"), "7", "0.56&#215;", "0.56&#215;", "0.69&#215;", "0.70&#215;", "0"],
            [tt_sm("b-parasite"), "28", "0.52&#215;", "0.63&#215;", "0.79&#215;", "0.91&#215;", "0"],
            [tt_sm("TinyFPGA-BX"), "39", "0.93&#215;", "0.95&#215;", "1.00&#215;", "0.97&#215;", "0"],
            [tt_sm("twonkie"), "56", "1.05&#215;", "0.94&#215;", "0.95&#215;", "1.04&#215;", "0"],
            [tt_sm("ethersweep"), "93", "1.14&#215;", "1.34&#215;", "1.30&#215;", "1.41&#215;", "0"],
            [tt_sm("tokay-lite-pcb"), "171", "0.70&#215;", "0.65&#215;", "0.83&#215;", "0.80&#215;", "0"],
            "---",
            [f"{tt_sm('ciaa_acc')} (OOD)", "546", "0.87&#215;", "0.98&#215;", "1.33&#215;", "1.10&#215;", "0"],
            [f"{tt_sm('boatcontrol')} (OOD)", "631", "1.57&#215;", "1.71&#215;", "1.50&#215;", "<b>1.40&#215;</b>", "0"],
        ],
        font_size=6.95,
    )

    doc.add_section("C", "Supplementary Diagnostic Curves")
    doc.add_paragraph(
        f"Figures A1&#8211;A3 preserve the pre-potential validation curves, PPO-AL health diagnostics, and {tt('Driverino-Shield')} qualitative layout for historical comparison.",
        indent=0.0,
    )
    doc.schedule_wide_float(doc.page_num + 1, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_heldout_eval_clean.png"],
        "max_h": 175.0,
        "caption": f"<b>Figure A1:</b> Pre-potential diagnostic validation greedy {tt('fp32')} evaluation (600 iters; mean overlap constant at 0.2856 mm{sup('2')} &#177; 10{sup('&#8722;13')}).",
        "bottom_pad": 12.0,
    })
    doc.schedule_wide_float(doc.page_num + 1, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_diagnostics.png"],
        "max_h": 145.0,
        "caption": f"<b>Figure A2:</b> Pre-potential PPO-AL critic MSE, entropy, and KL(&#960;&#8741;&#960;{sub('BC')}) diagnostics.",
        "bottom_pad": 12.0,
    })
    doc.schedule_wide_float(doc.page_num + 1, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_layout_driverino_crop.jpg"],
        "max_h": 155.0,
        "caption": f"<b>Figure A3:</b> Medium-board qualitative layout comparison on {tt('Driverino-Shield')} (56 parts).",
        "bottom_pad": 8.0,
    })
    doc.new_page()
    doc.finish()


if __name__ == "__main__":
    build_final_paper()
