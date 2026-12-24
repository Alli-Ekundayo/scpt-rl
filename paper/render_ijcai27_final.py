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
        "max_h": 158.0,
        "caption": (
            f"<b>Figure 1:</b> SCPT-RL architecture (4.86M params): Rust {tt('pcb_parser')} and semantic tagger feed "
            f"{tt('HeteroPCBEncoder')} (1.13M), {tt('SCPTPolicy')} cross-attention + &#916;HPWL residual (3.39M) "
            f"under {tt('courtyard_fallback')} + Guard 5 rings, and detached {tt('ValueHeads')} (335K) trained via "
            f"8&#215; <i>D</i>{sub('4')} BC &#8594; PHR PPO-AL + iter-0 KL."
        ),
        "bottom_pad": 6.0,
    })

    doc.schedule_wide_float(4, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_scaling_pareto.png"],
        "max_h": 140.0,
        "caption": (
            f"<b>Figure 2:</b> <b>(a)</b> Measured wall-clock time (s) vs. placeable <i>N</i> &#8712; [5, 631] (log&#8211;log) "
            f"on Test (9) + OOD (2) (631-part {tt('boatcontrol')}: SCPT-RL 56.2 s vs. SA-10&#215; 557 s, 9.9&#215; speedup). "
            f"<b>(b)</b> Quality-vs.-time frontier on Test (9) (95% bootstrap CIs): &#916;HPWL residual shifts SCPT-RL from 1.14&#215; to 0.73&#215; "
            f"(beating SA-matched 0.97&#215;, matching SA-10&#215; 0.70&#215; at 9.8&#215; lower wall-clock); Greedy reaches 0.63&#215; in 1.25 s."
        ),
        "bottom_pad": 6.0,
    })

    doc.schedule_wide_float(5, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_empirical_results.png"],
        "max_h": 128.0,
        "caption": (
            f"<b>Figure 3:</b> Verified empirical summary on Test (9) + OOD (2). "
            f"<b>(a)</b> Scale-stratified HPWL/expert. "
            f"<b>(b)</b> 2-seed ablation &#916;HPWL vs. SCPT-RL (+Pot.) (0.73&#215; Test / 1.23&#215; OOD): removing &#916;HPWL potential (09) costs +0.42&#215; Test / +0.99&#215; OOD. "
            f"<b>(c)</b> Deterministic {tt('pcb_router')} common-net routed WL vs. vias."
        ),
        "bottom_pad": 6.0,
    })

    doc.schedule_wide_float(6, {
        "kind": "figure_wide",
        "paths": ["paper/figures/fig_lagrangian.png", "paper/figures/fig_bc_drift.png"],
        "side_by_side": True,
        "width_fracs": [0.42, 0.58],
        "max_h": 102.0,
        "gap": 6.0,
        "caption": (
            f"<b>Figure 4:</b> Pre-potential diagnostic run (600 iters) motivating Guard 5 rings and iter-0 KL anchoring. "
            f"<b>Left:</b> Only &#955;{sub('c_decap')} bound (&#8594;5.2) under loose p90 budgets. "
            f"<b>Right:</b> Exact-cell BC NLL drifted 7.16 &#8594; 10.3 (above 9.17 legal uniform), mirroring 1,000-iter (&#8722;Pot.) drift (1.14&#215; &#8594; 1.45&#215;)."
        ),
        "bottom_pad": 6.0,
    })

    doc.schedule_wide_float(7, {
        "kind": "figure_wide",
        "paths": [
            "paper/figures/fig_layout_gw_crop.jpg",
            "paper/figures/fig_layout_ciaa_crop.jpg",
        ],
        "max_h": 94.0,
        "gap": 3.0,
        "caption": (
            f"<b>Figure 5:</b> Pre-potential layouts on {tt('gw')} (165 parts, top) and OOD {tt('ciaa_acc')} (566 parts, bottom): "
            f"hard masking removes native overlap (48/16 &#8594; 0 mm{sup('2')}), while the &#916;HPWL residual resolves off-center drift (1.70&#215; &#8594; 0.96&#215; on {tt('ciaa_acc')})."
        ),
        "bottom_pad": 6.0,
    })

    # Page 1 Title & Double-Blind Authors
    doc.start_page1_title(
        "SCPT-RL: A Sparse Coupled Placement Transformer Architecture\nfor Domain-Aware Printed Circuit Board Placement",
        "Anonymous Authors",
        "",
        "",
    )

    doc.add_abstract(
        f"Automating printed circuit board (PCB) placement with reinforcement learning (RL) requires scaling from compact circuits to multi-domain boards under strict physical and electrical rules. Prior frameworks such as RL-PCB [Vassallo and Bajada, 2024] use local perturbation with soft overlap penalties, lacking global netlist coupling, constructive courtyard legality, and electrical semantics. We propose <b>SCPT-RL</b>, combining deterministic domain tagging, a tripartite Component&#8211;Pad&#8211;Net GNN, a Sparse Coupled Placement Transformer with multi-scale distance biases, a physics-informed exact &#916;HPWL energy residual, and 6-tier fallback courtyard and Guard 5 parent-ring masking, trained via 8&#215; <i>D</i>{sub('4')} behavioral cloning and PHR Augmented Lagrangian PPO. On a repository- and family-disjoint 78-board KiCad corpus (58 train, 9 val, 9 untouched test, 2 OOD mega-boards up to 677 parts), SCPT-RL reaches 0.73&#215; untouched Test HPWL (95% CI [0.61, 0.86]), 0.73&#215; common-net routed WL, 1.15&#8211;1.23&#215; OOD HPWL, zero placed-part overlap, and 0.00% pad-fallback at 9.97 s/board&#8212;beating matched-time simulated annealing (0.97&#215; Test, 2.39&#215; OOD) and matching 10&#215;-budget SA (0.70&#215; Test, 1.39&#215; OOD) at 9.8&#215; lower wall-clock. Controlled ablations isolate the &#916;HPWL residual as the key driver (+0.42&#215; Test, +0.99&#215; OOD) and show greedy min-&#916;HPWL under our mask achieves 0.63&#215; HPWL in 1.25 s, while SCPT-RL excels on domain separation (1.08&#215; vs. 1.34&#215;), decoupling/protection, and 631-part OOD lookahead."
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
        "We propose <b>SCPT-RL</b> (Sparse Coupled Placement Transformer with Reinforcement Learning) and test a pre-registered hypothesis: <i>global constructive cross-attention paired with hard geometric/parent-ring masking and a physics-informed wirelength potential delivers strong quality-per-second on strictly legal multi-domain PCBs across medium, large, and 500+-part boards, competing favorably with simulated annealing while preserving electrical domain structure.</i> Our contributions are fourfold:"
    )
    doc.add_list_item("1.", f"<b>Constructive Domain-Aware Architecture:</b> Deterministic 14-role/4-domain semantic tagging, tripartite Component&#8211;Pad&#8211;Net GNN, 4-layer Sparse Coupled Placement Transformer with multi-scale distance biases, null context slot, component-conditioned exact &#916;HPWL energy residual, and 6-tier {tt('courtyard_fallback')} + Guard 5 parent-ring masking.")
    doc.add_list_item("2.", "<b>Strict Disjoint 78-Board Benchmark &amp; External Baselines:</b> 58 train, 9 val, 9 untouched test, and 2 untouched OOD mega-boards (566&#8211;677 parts) plus unseen RL-PCB circuits, benchmarked against native/legalized experts, greedy min-&#916;HPWL, and matched/10&#215; simulated annealing under identical masks with measured wall-clock scaling and deterministic common-net routing.")
    doc.add_list_item("3.", f"<b>Nine Controlled 2-Seed Ablations:</b> Retrained ablations isolating the &#916;HPWL potential, 8&#215; <i>D</i>{sub('4')} augmentation, 20-dim pair features, multi-scale distance bias, tripartite GNN, null slot, KL anchoring (&#946;{sub('KL')} &#8712; &#123;0.02, 0.08&#125;), and soft decap training.")
    doc.add_list_item("4.", "<b>Candid Diagnosis of Constructive Masking vs. Learned Residuals:</b> Empirical proof that physics-informed residuals unlock a 0.42&#215; in-distribution and 0.99&#215; OOD leap over pure-attention RL, alongside a transparent analysis of why greedy min-&#916;HPWL under our ordering and mask outperforms pure wirelength search while SCPT-RL excels on domain separation, protection, and 631-part OOD generalization.")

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
    doc.add_paragraph("Figure 1 summarizes the SCPT-RL pipeline (4,863,769 total parameters).", indent=0.0)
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
        f"Rather than quadratic self-attention over all grid cells, {tt('SCPTPolicy')} (3.39M params) runs 4 layers of 8-head cross-attention [Vaswani et al., 2017]. Grid coordinates <b>x</b>{sub('q')} and placed coordinates <b>x</b>{sub('j')} are isotropically normalized into [&#8722;1, 1]{sup('2')} over legal cells and lifted via 8-band dyadic Fourier features [Tancik et al., 2020] &#947;(<b>x&#771;</b>) &#8712; &#8477;{sup('34')}. Queries <b>q</b>{sub('q')} = <b>W</b>{sub('Q')}[<b>z</b>{sub('*')}; &#947;(<b>x&#771;</b>{sub('q')})] attend <i>sparsely</i> over the <i>P</i> placed components coupled with 20-dim live pair features <b>f</b>{sub('pair')}(*, <i>j</i>) (14 geometric/netlist cues plus 6 semantic relationship flags: decap/bulk/protection/crystal partner, same domain, analog&#8211;noisy cue).",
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
    doc.add_subsection("5.1", "Strict Disjoint 78-Board Split and RL-PCB Circuits")
    doc.add_paragraph(
        f"We assemble 78 real KiCad boards from open-source repositories spanning power controllers, FPGA modules, IoT sensors, USB-PD analyzers, motor shields, and industrial SBCs, enforcing strict <b>repository- and project-family separation</b> across four partitions in {tt('configs/kaggle_ijcai.yaml')}: (1) <b>58 Train</b> (5&#8211;207 parts, 42 repos); (2) <b>9 Validation</b> (3 Small, 4 Medium, 2 Large; used strictly for BC early stopping and {tt('best.pt')} selection); (3) <b>9 Untouched Test</b> (4 Small 5&#8211;11 total / 5&#8211;9 placeable; 3 Medium 29&#8211;59 / 28&#8211;56 placeable; 2 Large 110&#8211;177 / 93&#8211;171 placeable); and (4) <b>2 Untouched OOD Mega-Boards</b> exceeding the largest training board by 2.7&#8211;3.3&#215; ({tt('ciaa_acc')}: 566 total / 546 placeable; {tt('boatcontrol')}: 677 total / 631 placeable). We also benchmark on RL-PCB&#8217;s published KiCad circuits [Vassallo and Bajada, 2024], explicitly excluding the 2 circuits present in our training split ({tt('PModBoard')}, {tt('bistable_oscillator')}) to report strictly on the <b>7 unseen RL-PCB circuits</b>.",
        indent=0.0,
    )

    doc.add_subsection("5.2", "External Baselines Under Identical Hard Masks")
    doc.add_paragraph(
        f"Every method executes inside the identical {tt('courtyard_fallback')} + Guard 5 mask, locked-part fixture, and evaluation harness ({tt('scripts/eval_baselines.py')}):",
        indent=0.0,
    )
    doc.add_list_item("&#8226;", f"<b>Native Expert &amp; Expert-Legalized:</b> Native KiCad layouts serve as 1.00&#215; reference (27.77 mm{sup('2')} total courtyard overlap on Test+OOD, of which 1.16 mm{sup('2')} is pre-existing overlap among mechanically locked parts on {tt('ethersweep')} 5.14 mm{sup('2')} and {tt('boatcontrol')} 7.57 mm{sup('2')}, and 26.61 mm{sup('2')} is placed-part overlap). <b>Expert-Legalized</b> snaps rejected expert moves to the nearest legal cell, yielding 0.00 mm{sup('2')} placed-part overlap.")
    doc.add_list_item("&#8226;", f"<b>Random-Legal (3 seeds):</b> Uniformly samples legal actions along &#960;{sub('ord')}.")
    doc.add_list_item("&#8226;", f"<b>Greedy min-&#916;HPWL Constructive:</b> Selects the exact legal cell minimizing immediate &#916;HPWL{sub('t')} along &#960;{sub('ord')} under the identical mask, isolating what the learned policy adds beyond ordering and masking.")
    doc.add_list_item("&#8226;", f"<b>Simulated Annealing under {tt('courtyard_fallback')} (3 seeds):</b> Refined via mask-filtered relocations and rotations at <b>SA-matched</b> (equal wall-clock per board to SCPT-RL) and <b>SA-10&#215;</b> (10&#215; wall-clock budget).")
    doc.add_list_item("&#8226;", f"<b>SCPT-RL Variants (2 seeds each: 42, 123):</b> <b>SCPT-RL (+Pot., &#946;=0.02)</b> and <b>SCPT-RL (+Pot., &#946;=0.08)</b> use the full master architecture with the &#916;HPWL potential (150 PPO iters, {tt('fp16')} train / {tt('fp32')} eval); <b>SCPT-RL (&#8722;Pot.)</b> runs the pre-potential attention policy for 1,000 iters (matching ablation {tt('09_no_hpwl_potential')} at 150 iters).")

    doc.add_subsection("5.3", "Metrics, Common-Net Routing, and Uncertainty")
    doc.add_paragraph(
        f"We report stratified geometric-mean HPWL ratio to native expert with <b>2,000-resample bootstrap 95% CIs</b>, measured CUDA-synchronized wall-clock (s/board) vs. <i>N</i>, exact Tier 1&#8211;4 fallback firing rates, and post-placement routing via deterministic {tt('pcb_router')} (seeded A* rip-up-and-reroute, 4 iterations, &#8804;250 parts) strictly over <b>commonly completed nets</b> (routed(method) &#8745; routed(expert)) alongside raw completion rate.",
        indent=0.0,
    )

    # TABLE 2: Main Benchmark
    doc.add_table(
        caption=f"<b>Table 2:</b> Stratified greedy {tt('fp32')} HPWL ratio to native expert (&#8595;, geomean) on untouched <b>Test (9) + OOD (2)</b>, placed-part courtyard overlap (mm{sup('2', 5400)}, excluding constant 1.16 mm{sup('2', 5400)} locked-part overlap), and mean wall-clock time (s/board).",
        headers=["Method", "Test (9)", "Med.", "Large", "OOD (2)", "Pl. Ov.", "Time"],
        col_widths=[69.0, 29.0, 27.0, 28.0, 31.0, 29.0, 30.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["Expert (native)", "1.00&#215;", "1.00&#215;", "1.00&#215;", "1.00&#215;", "26.61", "&#8211;"],
            ["Expert (legal.)", "1.02&#215;", "1.03&#215;", "1.07&#215;", "1.08&#215;", "0.00", "0.96"],
            ["Random-Legal (3s)", "1.71&#215;", "2.26&#215;", "2.32&#215;", "3.12&#215;", "0.00", "0.98"],
            ["<b>Greedy &#916;HPWL</b>", "<b>0.63&#215;</b>", "<b>0.80&#215;</b>", "<b>0.89&#215;</b>", "1.17&#215;", "<b>0.00</b>", "<b>1.25</b>"],
            ["SA-matched (3s)", "0.97&#215;", "1.29&#215;", "1.54&#215;", "2.39&#215;", "0.00", "9.75"],
            ["SA-10&#215; (3s)", "0.70&#215;", "0.92&#215;", "1.04&#215;", "1.39&#215;", "0.00", "97.44"],
            "---",
            [f"SCPT-RL (&#8722;Pot., 2s){sup('&#8224;', 5600)}", "1.14&#215;", "1.61&#215;", "1.49&#215;", "2.20&#215;", "0.00", "9.75"],
            ["<b>SCPT-RL (+Pot., 2s)</b>", "<b>0.73&#215;</b>", "0.98&#215;", "0.99&#215;", "1.23&#215;", "<b>0.00</b>", "9.97"],
            ["SCPT-RL (+Pot., &#946;.08)", "0.78&#215;", "1.16&#215;", "1.06&#215;", "<b>1.15&#215;</b>", "<b>0.00</b>", "10.01"],
        ],
        footnote=(
            f"95% CIs on Test (9): Greedy [0.48, 0.80], SA-10&#215; [0.52, 0.90], SCPT-RL (+Pot.) [0.61, 0.86], (+Pot., &#946;.08) [0.63, 0.96], "
            f"SA-matched [0.72, 1.27], (&#8722;Pot.) [0.93, 1.37]. Prior pad-only baseline hacked overlap (0.77&#215; at 140 mm{sup('2', 5200)}). "
            f"{sup('&#8224;', 5600)}1,000-iter best (1.45&#215; at final iter 1,000)."
        ),
        font_size=7.0,
    )

    # SECTION 6
    doc.add_section("6", "Results")
    doc.add_subsection("6.1", "Main Benchmark, Legality Audit, and Wall-Clock Scaling")
    doc.add_paragraph(
        "Table 2 and Figures 2&#8211;3 report the full benchmark across untouched Test (9) and OOD Mega (2). Four findings stand out:",
        indent=0.0,
    )
    doc.add_list_item("1.", f"<b>Physics-Informed Residual Unlocks Scale Generalization:</b> Pure cross-attention without the &#916;HPWL residual (SCPT-RL (&#8722;Pot.)) achieves 1.14&#215; Test [0.93, 1.37] and 2.20&#215; OOD Mega (degrading to 1.45&#215; Test / 2.72&#215; OOD by iter 1,000). Injecting the exact normalized &#916;HPWL energy residual (SCPT-RL (+Pot.), 150 iters) slashes Test HPWL to <b>0.73&#215;</b> [0.61, 0.86] (0.50&#215; Small, 0.98&#215; Medium, 0.99&#215; Large) and cuts OOD Mega nearly in half to <b>1.23&#215;</b> (0.96&#215; on 546-part {tt('ciaa_acc')}), with &#946;{sub('KL')}=0.08 reaching <b>1.15&#215;</b> OOD (0.98&#215; {tt('ciaa_acc')}, 1.34&#215; [seed 42: 1.16&#215;] on 631-part {tt('boatcontrol')}).")
    doc.add_list_item("2.", f"<b>Decisive Win Over SA-Matched and 9.8&#215; Speedup Over SA-10&#215;:</b> At matched wall-clock (9.97 s vs. 9.75 s), SCPT-RL (+Pot.) beats SA-matched by 25% on Test (0.73&#215; vs. 0.97&#215;) and 49% on OOD Mega (1.23&#215; vs. 2.39&#215;). Against SA-10&#215; (97.44 s/board; 556.8 s on {tt('boatcontrol')}), SCPT-RL (+Pot.) closely matches Test HPWL (0.73&#215; vs. 0.70&#215;) and beats SA-10&#215; on Large (0.99&#215; vs. 1.04&#215;) and OOD Mega (1.15&#8211;1.23&#215; vs. 1.39&#215;) at <b>9.8&#215;</b> lower wall-clock.")
    doc.add_list_item("3.", f"<b>Greedy min-&#916;HPWL Is a Formidable Baseline:</b> Under our identical parent-first ordering and {tt('courtyard_fallback')} + Guard 5 mask, simple Greedy achieves <b>0.63&#215;</b> [0.48, 0.80] Test HPWL (0.80&#215; Med, 0.89&#215; Large) in 1.25 s on CPU, outperforming both SA-10&#215; and every neural variant on average wirelength. As analyzed in Section 7, this isolates the large contribution of our ordering and masking harness while showing where learned attention adds value (domain separation and 631-part OOD lookahead).")
    doc.add_list_item("4.", f"<b>Zero Placed-Part Overlap &amp; 0.00% Tier-4 Fallback:</b> Every legal method attains 0.00 mm{sup('2')} placed-part overlap across all 11 boards (the constant 1.16 mm{sup('2')} raw overlap stems strictly from pre-existing locked-part intersections on {tt('ethersweep')} 5.14 mm{sup('2')} and {tt('boatcontrol')} 7.57 mm{sup('2')}). Across 3,186 Test+OOD steps, Tier-4 {tt('pad_hull')} fallback fires <b>0.00%</b> of the time (Table 6).")

    doc.add_subsection("6.2", "Common-Net Routing and Unseen RL-PCB Circuits")
    doc.add_paragraph(
        f"Table 3 and Figure 3(c) report deterministic {tt('pcb_router')} metrics strictly over <b>commonly completed nets</b> on Test (9) plus the <b>7 unseen RL-PCB circuits</b>. SCPT-RL (+Pot., &#946;=0.02) achieves 98.0% completion (matching native expert 98.3%), <b>0.73&#215;</b> common-net routed WL (beating SA-matched 0.99&#215;, Expert-Legalized 0.98&#215;, and matching SA-10&#215; 0.74&#215;), and <b>1.21&#215;</b> common-net vias (vs. SA-matched 1.96&#215;, SCPT-RL (&#8722;Pot.) 1.98&#215;, and Expert-Legalized 1.47&#215;). Greedy reaches 0.64&#215; routed WL and 1.06&#215; vias on Test and 0.35&#215; routed WL on the 7 unseen RL-PCB circuits (vs. SA-10&#215; 0.41&#215;, SA-matched 0.56&#215;, and SCPT-RL (&#8722;Pot.) 0.72&#215;; +Pot. evaluation on RL-PCB circuits was omitted in the initial harness and is noted in Limitations).",
        indent=0.0,
    )

    doc.add_table(
        caption=f"<b>Table 3:</b> Deterministic {tt('pcb_router')} common-net routed WL, common-net vias, and raw completion on Test (9) + unseen RL-PCB circuits (7 boards, excluding 2 training circuits).",
        headers=["Method", "Comp.%", "Com. WL", "Com. Via", "RL-PCB (7)"],
        col_widths=[73.0, 38.0, 44.0, 44.0, 44.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["Expert (native)", "98.3%", "1.00&#215;", "1.00&#215;", "1.00&#215;"],
            ["Expert (legal.)", "98.2%", "0.98&#215;", "1.47&#215;", "0.98&#215;"],
            ["Random-Legal (3s)", "97.8%", "1.59&#215;", "2.85&#215;", "&#8211;"],
            ["<b>Greedy &#916;HPWL</b>", "97.9%", "<b>0.64&#215;</b>", "<b>1.06&#215;</b>", "<b>0.35&#215;</b>"],
            ["SA-matched (3s)", "98.6%", "0.99&#215;", "1.96&#215;", "0.56&#215;"],
            ["SA-10&#215; (3s)", "98.0%", "0.74&#215;", "1.16&#215;", "0.41&#215;"],
            "---",
            ["SCPT-RL (&#8722;Pot., 2s)", "98.4%", "1.10&#215;", "1.98&#215;", "0.72&#215;"],
            ["<b>SCPT-RL (+Pot., 2s)</b>", "98.0%", "<b>0.73&#215;</b>", "<b>1.21&#215;</b>", f"&#8211;{sup('*', 5600)}"],
            ["SCPT-RL (+Pot., &#946;.08)", "98.1%", "0.79&#215;", "1.39&#215;", f"&#8211;{sup('*', 5600)}"],
        ],
        footnote=f"{sup('*', 5600)}RL-PCB harness evaluated pre-potential checkpoints; all 7 unseen RL-PCB circuits achieved 100% net completion across every method.",
        font_size=7.15,
    )

    doc.add_subsection("6.3", "Calibrated 10-Rule Scorecard Across All Methods")
    doc.add_paragraph(
        "Applying our pre-hoc calibration criterion (excluding rules where native expert violation rate exceeds 0.40: orientation inconsistency 0.63 and protection-order violation 0.47), Table 4 compares all methods on the <b>10 calibrated rules</b>. Hard-masked physical rules (edge clearance, keep-outs, HV creepage, mechanical poses) hold at 0.00 by construction across every legal method. Crucially, adding the &#916;HPWL potential and Guard 5 rings repairs the severe electrical regressions seen in the unanchored diagnostic baseline (decap 1.79&#215;&#8594;<b>1.01&#215;</b>, crystal 2.18&#215;&#8594;<b>0.84&#215;</b>, diff-pair 2.35&#215;&#8594;1.25&#215;). Compared to <b>Greedy</b> and <b>SA-10&#215;</b>, SCPT-RL (+Pot.) achieves strictly better <b>domain separation</b> (hull overlap <b>1.08&#8211;1.20&#215;</b> and intrusion <b>1.04&#8211;1.17&#215;</b> vs. Greedy 1.34&#215;/1.30&#215; and SA-10&#215; 1.28&#215;/1.28&#215;), tighter <b>protection</b> placement (<b>1.48&#215;</b> vs. Greedy 1.56&#215;, SA-10&#215; 2.18&#215;), and tighter <b>decoupling</b> (<b>1.01&#215;</b> vs. Greedy 1.04&#215;, SA-10&#215; 1.23&#215;), whereas Greedy remains ahead on bulk caps (0.91&#215;), crystals (0.76&#215;), and diff-pair asymmetry (0.87&#215;).",
        indent=0.0,
    )

    doc.add_table(
        caption="<b>Table 4:</b> Calibrated 10-rule scorecard (policy &#247; expert mean, &#8595;) on Test+OOD (11 boards). Hard-masked rules hold at 0.00 by construction.",
        headers=["Calibrated Rule", "Greedy", "SA-10&#215;", "(&#8722;Pot.)", "(+Pot.)", "(&#946;.08)"],
        col_widths=[88.0, 31.0, 32.0, 31.0, 31.0, 30.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["Edge clr. / keep-out / HV", "0.00", "0.00", "0.00", "<b>0.00</b>", "<b>0.00</b>"],
            ["Mech. enclosure pose", "0.00", "0.00", "0.00", "<b>0.00</b>", "<b>0.00</b>"],
            ["Edge-IO dist. to edge", "1.09&#215;", "1.06&#215;", "1.05&#215;", "1.07&#215;", "<b>1.02&#215;</b>"],
            ["Prot. &#8594; conn. dist.", "1.56&#215;", "2.18&#215;", "1.76&#215;", "<b>1.48&#215;</b>", "1.72&#215;"],
            ["Bulk cap &#8594; reg/conn", "<b>0.91&#215;</b>", "2.58&#215;", "2.40&#215;", "1.14&#215;", "1.57&#215;"],
            ["<b>Domain hull overlap</b>", "1.34&#215;", "1.28&#215;", "1.16&#215;", "1.20&#215;", "<b>1.08&#215;</b>"],
            ["<b>Domain intrusion rate</b>", "1.30&#215;", "1.28&#215;", "1.09&#215;", "1.17&#215;", "<b>1.04&#215;</b>"],
            ["<b>Decap &#8594; IC pwr pin</b>", "1.04&#215;", "1.23&#215;", "1.23&#215;", "<b>1.01&#215;</b>", "1.57&#215;"],
            ["Crystal &#8594; IC pin", "<b>0.76&#215;</b>", "1.06&#215;", "1.30&#215;", "0.84&#215;", "1.14&#215;"],
            ["Diff-pair asym.", "<b>0.87&#215;</b>", "1.27&#215;", "1.31&#215;", "1.25&#215;", "1.34&#215;"],
        ],
        font_size=7.05,
    )

    doc.add_subsection("6.4", "Nine Controlled 2-Seed Ablations")
    doc.add_paragraph(
        "Table 5 and Figure 3(b) summarize all 9 retrained 2-seed ablations (150 PPO iters each):",
        indent=0.0,
    )
    doc.add_list_item("&#8226;", "<b>Exact &#916;HPWL Potential (09) Is Essential:</b> Removing Eq. (4) causes the single largest collapse in the study: Test HPWL degrades 0.73&#215; &#8594; <b>1.15&#215;</b> (+0.42&#215;), OOD Mega 1.23&#215; &#8594; <b>2.22&#215;</b> (+0.99&#215;), common-net WL 0.73&#215; &#8594; 1.10&#215;, vias 1.21&#215; &#8594; 1.95&#215;, and diff-pair asymmetry 1.25&#215; &#8594; 2.63&#215;.")
    doc.add_list_item("&#8226;", f"<b>Augmentation, Pair Features, &amp; Distance Bias Drive Routability &amp; OOD Stability:</b> Removing 8&#215; <i>D</i>{sub('4')} (07) worsens Test HPWL (0.79&#215;), OOD (1.36&#215;), routed WL (0.80&#215;), and vias (<b>1.63&#215;</b>). Removing 20-dim pair features (08) inflates vias to <b>1.60&#215;</b> and bulk/protection distances. Removing distance bias (06) degrades OOD stability to <b>1.43&#215;</b> (seed 42 spikes to 1.78&#215;) and decap to <b>1.81&#215;</b>. Removing GNN (04) or null slot (05) has minor HPWL impact once the &#916;HPWL potential is active, yet both inflate common-net vias (1.21&#215; &#8594; 1.42&#215;).")
    doc.add_list_item("&#8226;", f"<b>KL Anchoring Trade-Off (02 vs. 03):</b> Increasing &#946;{sub('KL')} from 0.02 to 0.08 trades modest Test HPWL (0.73&#215; &#8594; 0.78&#215;) for improved domain separation (1.20&#215; &#8594; 1.08&#215; hull; 1.17&#215; &#8594; 1.04&#215; intrusion) and best OOD Mega HPWL (<b>1.15&#215;</b>, with {tt('boatcontrol')} 1.57&#215; &#8594; 1.34&#215;).")
    doc.add_list_item("&#8226;", f"<b>Soft Decap Audit Caveat (01):</b> Training 01 without rings still worsened decap (1.30&#215; vs. 1.01&#215;), though the unified evaluator loaded the master config with Guard 5 rings active at test time (confirmed by {tt('boatcontrol')} firing 32 Tier-1b ring steps), so true mask-off evaluation of 01 remains required for a strict hard-vs.-soft claim.")

    doc.add_table(
        caption="<b>Table 5:</b> Controlled 2-seed ablation matrix (150 PPO iters, seeds 42 &amp; 123) on Test (9) HPWL, OOD Mega (2), common-net routed WL/vias, and decap ratio.",
        headers=["Variant (2 seeds)", "Test (9)", "OOD (2)", "cWL", "cVia", "Decap"],
        col_widths=[90.0, 31.0, 32.0, 30.0, 30.0, 30.0],
        aligns=[ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["<b>Full (+Pot., &#946;=0.02)</b>", "0.73&#215;", "1.23&#215;", "0.73&#215;", "1.21&#215;", "<b>1.01&#215;</b>"],
            "---",
            [f"01 Soft decap (train no-ring){sup('*', 5600)}", "0.71&#215;", "1.19&#215;", "0.74&#215;", "1.14&#215;", "1.30&#215;"],
            ["03 Stronger KL (&#946;=0.08)", "0.78&#215;", "<b>1.15&#215;</b>", "0.79&#215;", "1.39&#215;", "1.57&#215;"],
            "---",
            ["04 No GNN (layers=0)", "0.72&#215;", "1.29&#215;", "0.71&#215;", "1.42&#215;", "1.12&#215;"],
            ["05 No null context slot", "0.71&#215;", "1.18&#215;", "0.74&#215;", "1.42&#215;", "1.23&#215;"],
            ["06 No distance bias", "0.71&#215;", "1.43&#215;", "0.72&#215;", "1.37&#215;", "1.81&#215;"],
            [f"07 No <i>D</i>{sub('4', 5800)} aug.", "0.79&#215;", "1.36&#215;", "0.80&#215;", "1.63&#215;", "1.02&#215;"],
            ["08 No pair features", "0.76&#215;", "1.21&#215;", "0.75&#215;", "1.60&#215;", "1.27&#215;"],
            ["<b>09 No &#916;HPWL potential</b>", "<b>1.15&#215;</b>", "<b>2.22&#215;</b>", "<b>1.10&#215;</b>", "<b>1.95&#215;</b>", "1.18&#215;"],
        ],
        footnote=f"{sup('*', 5600)}Trained with {tt_sm('enforce_parent_rings=false')} but evaluated under the shared master mask (see Section 7).",
        font_size=7.0,
    )

    # SECTION 7
    doc.add_section("7", "Discussion and Limitations")
    doc.add_paragraph(
        f"<b>Why Greedy min-&#916;HPWL Beats Learned Residuals on Average Wirelength&#8212;and Where SCPT-RL Wins.</b> Evaluating Greedy under our exact mask and parent-first ordering yields a critical insight: <b>parent-first ordering + Guard 5 rings + exact 1-step &#916;HPWL already solves most wirelength minimization</b> (0.63&#215; Test HPWL, 0.64&#215; routed WL, 1.06&#215; vias in 1.25 s on CPU). Four mechanisms explain why SCPT-RL (+Pot.) (0.73&#215;) stops short of Greedy despite Eq. (4): (1) BC pretraining initializes &#946; from human layouts (~1.59&#215; longer than Greedy) with &#963;=1.5-cell smoothing, capping &#946;; (2) board-diagonal normalization compresses near-optimal logit gaps to <i>O</i>(0.02&#946;), easily overridden by &#8467;{sub('attn')}; (3) permanent KL anchoring (&#946;{sub('KL')} &#8712; &#123;0.02, 0.08&#125;, target KL 0.015, lr=6&#215;10{sup('&#8722;5')}) resists sharpening &#946; beyond &#960;{sub('BC,0')}; and (4) spread, Tier-2, and Lagrangian terms explicitly trade raw HPWL for non-HPWL goals. Consequently, SCPT-RL (+Pot.) beats Greedy on non-myopic criteria: <b>domain separation</b> (1.08&#8211;1.20&#215; hull / 1.04&#8211;1.17&#215; intrusion vs. 1.34&#215;/1.30&#215;), <b>protection</b> (1.48&#215; vs. 1.56&#215;), <b>decap</b> (1.01&#215; vs. 1.04&#215;), and <b>631-part OOD lookahead</b> on {tt('boatcontrol')} (1.34&#215; [seed 42: 1.16&#215;] vs. Greedy 1.57&#215; and SA-10&#215; 1.48&#215;).",
        indent=0.0,
    )
    doc.add_paragraph(
        f"<b>Mask Relaxation Audit and Scale Behavior.</b> Figure 5 illustrates how hard masking eliminates native overlap on {tt('gw')} and {tt('ciaa_acc')} while pre-potential attention suffered off-center drift (1.70&#215; on {tt('ciaa_acc')}); adding the &#916;HPWL residual cuts {tt('ciaa_acc')} to 0.96&#215; (beating native expert HPWL with 0.00 mm{sup('2')} overlap). Table 6 audits exact Tier 1&#8211;4 firing across all 3,186 Test+OOD steps: Tier 1 holds on 100.0% of Test steps, 99.91% of {tt('ciaa_acc')}, and 95.09% of {tt('boatcontrol')}, with only minor Guard 5 ring relaxations (T1b/T1c) and <b>0.00% Tier-2/3/4 fallback</b>."
    )
    doc.add_table(
        caption=f"<b>Table 6:</b> Measured {tt('courtyard_fallback')} + Guard 5 step firing rates (%) for SCPT-RL (+Pot., 2s) across Test (832 steps), {tt('ciaa_acc')} (1,092), and {tt('boatcontrol')} (1,262).",
        headers=["Tier", "Active Constraints", "Test", "ciaa", "boat"],
        col_widths=[25.0, 125.0, 31.0, 31.0, 31.0],
        aligns=[ALIGN_LEFT, ALIGN_LEFT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            ["<b>T1</b>", "Full DRC + 1&#215; Guard 5 rings", "100.00", "99.91", "95.09"],
            ["<b>T1b</b>", "Full DRC + 2&#215; Guard 5 rings", "0.00", "0.09", "3.96"],
            ["<b>T1c</b>", "Full DRC (rings relaxed)", "0.00", "0.00", "0.95"],
            ["<b>T2</b>", "Keep-outs + courtyard &#8745; pad", "0.00", "0.00", "0.00"],
            ["<b>T3</b>", "Courtyard &#8745; pad only", "0.00", "0.00", "0.00"],
            ["<b>T4</b>", f"{tt_sm('pad_hull')} fallback (0 deadlocks)", "<b>0.00</b>", "<b>0.00</b>", "<b>0.00</b>"],
        ],
        font_size=7.05,
    )
    doc.add_paragraph(
        f"<b>Limitations &amp; Next Experiments.</b> Five limitations bound our claims: (1) +Pot. runs currently span 2 seeds at 150 PPO iters (while 1,000-iter runs preceded Eq. (4)); extending +Pot. to 3 seeds at 250&#8211;300 iters is an immediate next step; (2) ablation 01 must be re-evaluated with {tt('enforce_parent_rings=false')} at test time to isolate hard rings vs. soft {tt('c_decap')}; (3) unseen-7 RL-PCB circuits should be re-evaluated with +Pot.; (4) discrete 4-orientation grids exclude arbitrary angles; and (5) because Greedy already dominates 1-step wirelength, future RL rewards should directly target congestion, vias, and domain isolation."
    )

    # SECTION 8
    doc.add_section("8", "Conclusion")
    doc.add_paragraph(
        "We presented <b>SCPT-RL</b>, a constructive Sparse Coupled Placement Transformer for multi-domain KiCad PCB placement. On a strictly disjoint 78-board benchmark (3&#8211;677 parts) under identical hard masks, adding a physics-informed exact &#916;HPWL energy residual cuts untouched Test HPWL from 1.14&#215; to 0.73&#215; ([0.61, 0.86]) and OOD mega-board HPWL from 2.20&#215; to 1.15&#8211;1.23&#215; with zero placed-part overlap and 0.00% Tier-4 fallback&#8212;beating matched-time SA by 25% (49% OOD) and matching SA-10&#215; at 9.8&#215; lower wall-clock. Crucially, our external baseline audit shows greedy min-&#916;HPWL under our ordering and mask reaches 0.63&#215; HPWL in 1.25 s, pinpointing where learned RL adds complementary value&#8212;mixed-signal domain separation, protection, and 631-part OOD lookahead&#8212;and motivating congestion-aware residual RL. Code, configs, manifests, and notebooks will be released upon publication.",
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
        "[Vassallo and Bajada, 2024] Luke Vassallo and Josef Bajada. Learning to place electronic components on printed circuit boards with reinforcement learning. In <i>DATE</i>, 2024.",
        "[Vaswani et al., 2017] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, &#321;ukasz Kaiser, and Illia Polosukhin. Attention is all you need. In <i>NeurIPS</i>, 2017.",
    ]
    for r in refs:
        doc.add_paragraph(r, indent=0.0, font="Liberation Serif, 8.7", spacing=-0.75, space_after=2.6)

    # APPENDIX
    doc.new_page()
    doc.add_section("A", "Hyperparameters and Reproducibility")
    doc.add_paragraph(
        f"Table A1 documents {tt('configs/kaggle_ijcai.yaml')} (4,863,769 params, T4 {tt('fp16')} train / strict {tt('fp32')} logits &amp; eval).",
        indent=0.0,
    )
    doc.add_table(
        caption=f"<b>Table A1:</b> SCPT-RL master configuration ({tt('configs/kaggle_ijcai.yaml')}).",
        headers=["Parameter", "Value"],
        col_widths=[80.0, 163.0],
        aligns=[ALIGN_LEFT, ALIGN_LEFT],
        rows=[
            ["Model (4.86M params)", "<i>d</i>=256; 2 GNN MP; 4&#215;8 cross-attn; 4 rots"],
            ["&#916;HPWL residual", f"{tt_sm('use_hpwl_potential=true')}, &#946;{sub('0', 5800)}=softplus(0.5)"],
            ["Splits (78 boards)", "58 train | 9 val | 9 test | 2 OOD (566, 677)"],
            ["Guard 5 rings (mm)", "decap 8.0, xtal 10.0, prot 14.0, diff-pair 12.0"],
            ["BC warm-start", f"8&#215; <i>D</i>{sub('4', 5800)}, &#963;=1.5, AdamW 3&#215;10{sup('&#8722;4', 5800)}, pat. 5"],
            ["PPO-AL", f"lr=6&#215;10{sup('&#8722;5', 5800)}, {tt_sm('fp16')} train / {tt_sm('fp32')} eval, mb 32"],
            ["Anchoring", "&#946; &#8712; &#123;0.02, 0.08&#125; (iter-0 locked)"],
            ["Tightened budgets", "clr 0.001, decap 0.04, prot 0.07, dom 0.18"],
        ],
        font_size=7.4,
    )

    doc.add_section("B", "Per-Board Test + OOD Results &amp; Tier 4 Audit")
    doc.add_paragraph(
        "Table A2 reports per-board HPWL ratios to native expert on all 9 untouched Test and 2 OOD Mega boards alongside Tier-4 fallback counts (0 across every board).",
        indent=0.0,
    )
    doc.add_table(
        caption="<b>Table A2:</b> Per-board untouched Test (9) + OOD (2) HPWL/expert ratios (<i>N</i> = placeable parts) and Tier-4 fallback steps.",
        headers=["Board", "<i>N</i>", "Greedy", "SA-10&#215;", "(+Pot.)", "(&#946;.08)", "T4"],
        col_widths=[77.0, 22.0, 31.0, 32.0, 31.0, 30.0, 20.0],
        aligns=[ALIGN_LEFT, ALIGN_RIGHT, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER, ALIGN_CENTER],
        rows=[
            [tt_sm("tc_logger_max232"), "5", "0.36&#215;", "0.42&#215;", "0.44&#215;", "0.43&#215;", "0"],
            [tt_sm("tc_logger_silabs"), "8", "0.47&#215;", "0.38&#215;", "0.53&#215;", "0.57&#215;", "0"],
            [tt_sm("voltage_dl_afe"), "9", "0.41&#215;", "0.41&#215;", "0.41&#215;", "0.43&#215;", "0"],
            [tt_sm("MOD-RTC2_Rev_A"), "7", "0.56&#215;", "0.68&#215;", "0.65&#215;", "0.58&#215;", "0"],
            [tt_sm("b-parasite"), "28", "0.52&#215;", "0.76&#215;", "0.91&#215;", "1.51&#215;", "0"],
            [tt_sm("TinyFPGA-BX"), "39", "0.93&#215;", "1.04&#215;", "0.97&#215;", "1.17&#215;", "0"],
            [tt_sm("twonkie"), "56", "1.05&#215;", "0.95&#215;", "1.05&#215;", "0.89&#215;", "0"],
            [tt_sm("ethersweep"), "93", "1.14&#215;", "1.27&#215;", "1.26&#215;", "1.42&#215;", "0"],
            [tt_sm("tokay-lite-pcb"), "171", "0.70&#215;", "0.85&#215;", "0.77&#215;", "0.80&#215;", "0"],
            "---",
            [f"{tt_sm('ciaa_acc')} (OOD)", "546", "0.87&#215;", "1.30&#215;", "0.96&#215;", "0.98&#215;", "0"],
            [f"{tt_sm('boatcontrol')} (OOD)", "631", "1.57&#215;", "1.48&#215;", "1.57&#215;", "<b>1.34&#215;</b>", "0"],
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
