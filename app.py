"""GAIAVOX — Earth-Observation & Flood Disaster Decision-Support Dashboard.

Experimental decision-support web app for PromptWars x TechSpark.
No API keys or LLMs required; runs CPU-only within Streamlit Cloud limits.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import streamlit as st
from streamlit_folium import st_folium

from src.detect import (
    UploadValidationError,
    get_cached_yolo_session,
    run_detection_pipeline,
    validate_uploaded_image,
)
from src.export import (
    build_incident_summary_text,
    records_to_csv_bytes,
    records_to_geojson,
    records_to_geojson_bytes,
)
from src.flood import FLOOD_DISCLAIMER, estimate_flood_region
from src.map_view import build_disaster_map, generate_simulated_flood_scene
from src.priority import (
    DEFAULT_WEIGHTS,
    SIMULATED_RESOURCE_INVENTORY,
    TIER_STYLES,
    compute_zone_priorities,
    normalise_weights,
    suggest_provisional_deployments,
)
from src.records import build_detection_records, records_to_dataframe

DEMO_REGION = "Chennai, Tamil Nadu"
DEFAULT_LAT = 13.0827
DEFAULT_LON = 80.2707
PERSISTENT_BANNER = (
    "Experimental decision-support tool. Simulated data and estimates are labelled. "
    "Human responders retain final authority."
)

st.set_page_config(
    page_title="GAIAVOX · Flood Disaster Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_earthy_theme() -> None:
    """Apply forest-green, dark-olive, slate, and warm off-white styling with WCAG AA contrast."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F7F6F2;
            color: #1B2622;
        }
        [data-testid="stSidebar"] {
            background-color: #EAE7DF;
            border-right: 1px solid #C8C3B4;
        }
        .gaiavox-banner {
            background-color: #1B4332;
            color: #F7F6F2;
            padding: 0.65rem 1rem;
            border-radius: 6px;
            border-left: 5px solid #B45309;
            font-size: 0.92rem;
            font-weight: 600;
            margin-bottom: 0.85rem;
        }
        .gaiavox-hero {
            background: #233D31;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='320' height='120' viewBox='0 0 320 120'%3E%3Cpath d='M-20 80 Q 60 30 150 75 T 340 50' fill='none' stroke='%233A5A4A' stroke-width='1.1'/%3E%3Cpath d='M-20 100 Q 80 50 170 92 T 340 72' fill='none' stroke='%233A5A4A' stroke-width='0.9'/%3E%3Cpath d='M-20 55 Q 70 10 165 48 T 340 28' fill='none' stroke='%233A5A4A' stroke-width='0.8'/%3E%3C/svg%3E");
            color: #F7F6F2;
            padding: 1.05rem 1.25rem;
            border-radius: 8px;
            border: 1px solid #1B4332;
            margin-bottom: 1rem;
        }
        .gaiavox-hero h1 {
            margin: 0;
            font-size: 1.55rem;
            letter-spacing: 0.04em;
            color: #F7F6F2;
        }
        .gaiavox-hero p {
            margin: 0.25rem 0 0 0;
            font-size: 0.92rem;
            color: #E2E8E0;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #D4CFC2;
            border-top: 3px solid #2D6A4F;
            border-radius: 6px;
            padding: 0.75rem 0.9rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #334155;
            font-weight: 600;
        }
        .kpi-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #1B2622;
            margin-top: 0.15rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.1rem;
        }
        .tier-pill {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 4px;
            color: #FFFFFF;
            font-size: 0.80rem;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Checking CPU object detection model...")
def load_yolo_resource():
    """Load and cache the CPU ONNX Runtime session once per Streamlit worker."""
    return get_cached_yolo_session()


def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex[:10]
    if "input_rgb" not in st.session_state:
        st.session_state.input_rgb = generate_simulated_flood_scene()
        st.session_state.frame_id = "sample_chennai_flood_01"
        st.session_state.is_sample = True
        st.session_state.input_caption = (
            "Built-in SIMULATED aerial flood demo scene (Chennai, Tamil Nadu)."
        )
    if "weights" not in st.session_state:
        st.session_state.weights = {
            "people": 30,
            "flood_severity": 25,
            "road_accessibility": 20,
            "facility_proximity": 15,
            "resource_constraints": 10,
        }


def _find_local_sample_files() -> list[Path]:
    sample_dir = Path("data/sample")
    if not sample_dir.exists() or not sample_dir.is_dir():
        return []
    return sorted(
        [p for p in sample_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )


def main() -> None:
    _inject_earthy_theme()
    _init_session_state()

    # Sidebar: optional logo + frame input + map reference + detector settings
    with st.sidebar:
        logo_path = Path("assets/logo.png")
        if logo_path.exists():
            st.image(
                str(logo_path),
                caption="GAIAVOX",
                alt="GAIAVOX Earth-observation logo",
                width="stretch",
            )

        st.markdown("## Frame Input & Controls")
        uploaded = st.file_uploader(
            "Upload aerial/UAV image (JPG or PNG, max 25 MB)",
            type=["jpg", "jpeg", "png"],
            help="Validated in memory only; images are never written to disk.",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            try:
                img_rgb = validate_uploaded_image(raw_bytes, uploaded.name)
                file_sig = f"upload_{uploaded.name}_{len(raw_bytes)}"
                if st.session_state.get("last_upload_sig") != file_sig:
                    st.session_state.input_rgb = img_rgb
                    st.session_state.frame_id = Path(uploaded.name).stem[:32]
                    st.session_state.is_sample = False
                    st.session_state.last_upload_sig = file_sig
                    st.session_state.input_caption = (
                        f"Uploaded frame '{uploaded.name}' ({img_rgb.shape[1]}x{img_rgb.shape[0]} px)."
                    )
            except UploadValidationError as exc:
                st.error(f"Upload rejected: {exc}")

        local_samples = _find_local_sample_files()
        if local_samples:
            chosen_sample = st.selectbox(
                "Local sample in data/sample/",
                options=["Built-in simulated scene"] + [p.name for p in local_samples],
            )
        else:
            chosen_sample = "Built-in simulated scene"

        if st.button("Load sample", width="stretch"):
            if chosen_sample != "Built-in simulated scene":
                target = Path("data/sample") / chosen_sample
                try:
                    img_rgb = validate_uploaded_image(target.read_bytes(), target.name)
                    st.session_state.input_rgb = img_rgb
                    st.session_state.frame_id = target.stem
                    st.session_state.is_sample = True
                    st.session_state.input_caption = f"Sample image from data/sample/{target.name}."
                except UploadValidationError as exc:
                    st.error(f"Sample validation failed: {exc}")
            else:
                st.session_state.input_rgb = generate_simulated_flood_scene()
                st.session_state.frame_id = "sample_chennai_flood_01"
                st.session_state.is_sample = True
                st.session_state.input_caption = (
                    "Built-in SIMULATED aerial flood demo scene (Chennai, Tamil Nadu)."
                )
            st.session_state.pop("last_upload_sig", None)

        st.divider()
        st.markdown("## Map Reference Centre")
        st.caption(f"Demo region: {DEMO_REGION}. Coordinates placed around centre are APPROXIMATE.")
        centre_lat = st.number_input(
            "Reference Latitude",
            min_value=-89.9,
            max_value=89.9,
            value=DEFAULT_LAT,
            step=0.005,
            format="%.4f",
        )
        centre_lon = st.number_input(
            "Reference Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=DEFAULT_LON,
            step=0.005,
            format="%.4f",
        )

        st.divider()
        st.markdown("## Detection Settings")
        conf_thresh = st.slider(
            "Confidence threshold",
            min_value=0.15,
            max_value=0.85,
            value=0.28,
            step=0.05,
        )
        force_sim = st.checkbox(
            "Preview Tier 3 simulated detections",
            value=False,
            help="Demonstrate clearly labelled SIMULATED sample detections regardless of ONNX availability.",
        )

    # Persistent safety & honesty banner
    st.markdown(
        f'<div class="gaiavox-banner" role="alert">⚠️ {PERSISTENT_BANNER}</div>',
        unsafe_allow_html=True,
    )

    # Top Earth-observation header
    st.markdown(
        f"""
        <div class="gaiavox-hero">
            <h1>GAIAVOX · Earth-Observation &amp; Flood Response Intelligence</h1>
            <p>Demo Region: {DEMO_REGION} ({centre_lat:.4f}, {centre_lon:.4f}) ·
            Active Frame: <code>{st.session_state.frame_id}</code> ·
            Session: <code>{st.session_state.session_id}</code></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Run detection fallback chain & flood heuristic once per rerun
    image_rgb = st.session_state.input_rgb
    yolo_session, yolo_status = load_yolo_resource()

    det_result = run_detection_pipeline(
        image_rgb=image_rgb,
        yolo_session=yolo_session,
        yolo_status=yolo_status,
        conf_threshold=conf_thresh,
        is_sample_image=st.session_state.is_sample,
        force_simulated_fallback=force_sim,
    )
    flood_est = estimate_flood_region(image_rgb)

    h_frame, w_frame = det_result.annotated_rgb.shape[:2]
    gnss_source = "simulated" if st.session_state.is_sample else "unknown"
    records = build_detection_records(
        raw_detections=det_result.detections,
        session_id=st.session_state.session_id,
        frame_id=st.session_state.frame_id,
        model_id=det_result.model_id,
        data_provenance=det_result.data_provenance,
        image_width=w_frame,
        image_height=h_frame,
        centre_lat=centre_lat,
        centre_lon=centre_lon,
        gnss_source=gnss_source,
        geolocation_method="approximate",
    )

    weights_float = {k: float(v) for k, v in st.session_state.weights.items()}
    priorities = compute_zone_priorities(
        records=records,
        flood_severity_overall=flood_est.severity_score,
        flood_mask=flood_est.mask,
        centre_lat=centre_lat,
        centre_lon=centre_lon,
        weights=weights_float,
    )
    deployments = suggest_provisional_deployments(priorities)
    records_df = records_to_dataframe(records)

    tabs = st.tabs(
        ["Overview", "Detection", "Map", "Priority", "Export", "About / Limitations"]
    )

    # 1. OVERVIEW TAB — Map-focused executive view with compact KPI & priority panels
    with tabs[0]:
        st.markdown("### Operational Situation Overview")
        top_zone = priorities[0] if priorities else None
        top_style = TIER_STYLES.get(top_zone.tier if top_zone else "Medium", TIER_STYLES["Medium"])

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Detection Path</div>
                    <div class="kpi-value">{det_result.model_id}</div>
                    <div class="kpi-sub">Provenance: {det_result.data_provenance.upper()}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Detected Objects</div>
                    <div class="kpi-value">{len(records)}</div>
                    <div class="kpi-sub">Placement: SIMULATED PLACEMENT (approx.)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Flood Extent Proxy</div>
                    <div class="kpi-value">{flood_est.water_coverage_pct:.1f}%</div>
                    <div class="kpi-sub">{FLOOD_DISCLAIMER}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            z_score = f"{top_zone.score:.1f}/100" if top_zone else "N/A"
            z_tier = f"{top_style['shape']} {top_zone.tier}" if top_zone else "N/A"
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Top Zone (SIMULATED)</div>
                    <div class="kpi-value">{z_tier}</div>
                    <div class="kpi-sub">{top_zone.display_name if top_zone else ''} · {z_score}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.info(det_result.status_note)

        map_col, panel_col = st.columns([1.65, 1.0], gap="medium")
        with map_col:
            st.markdown("#### Interactive Disaster Map (SIMULATED PLACEMENT & Layers)")
            overview_map = build_disaster_map(centre_lat, centre_lon, records, priorities)
            st_folium(
                overview_map,
                height=440,
                use_container_width=True,
                returned_objects=[],
                key="overview_folium_map",
            )
            st.caption(
                "Map attribution: © OpenStreetMap contributors / Esri World Imagery. "
                "Markers show approximate SIMULATED PLACEMENT around map centre (±350 m)."
            )
        with panel_col:
            st.markdown("#### Response Priorities (3 SIMULATED Zones)")
            for zp in priorities:
                st_info = TIER_STYLES[zp.tier]
                st.markdown(
                    f'<span class="tier-pill" style="background:{st_info["color"]};">'
                    f'{st_info["shape"]} {zp.tier} · {zp.score:.1f}/100</span> '
                    f'<strong>{zp.display_name}</strong>',
                    unsafe_allow_html=True,
                )
                st.caption(zp.reason)

            st.markdown("#### Annotated Frame Preview")
            st.image(
                det_result.annotated_rgb,
                caption=f"{st.session_state.input_caption} | Model: {det_result.model_id}",
                alt=(
                    f"Annotated aerial frame showing {len(records)} detected objects "
                    f"using {det_result.model_id}."
                ),
                width="stretch",
            )

    # 2. DETECTION TAB
    with tabs[1]:
        st.markdown("### Object Detection & Heuristic Flood Estimate")
        st.info(f"**Active Fallback Path:** {det_result.status_note}")

        col_det, col_flood = st.columns(2, gap="medium")
        with col_det:
            st.markdown("#### Annotated Detections")
            st.image(
                det_result.annotated_rgb,
                caption=(
                    f"Annotated frame ({w_frame}x{h_frame} px) using {det_result.model_id} "
                    f"[{det_result.data_provenance}]. {len(records)} detection(s) shown."
                ),
                alt=(
                    f"Aerial flood frame with {len(records)} bounding boxes labelled by class "
                    f"and confidence from {det_result.model_id}."
                ),
                width="stretch",
            )
        with col_flood:
            st.markdown("#### Flood-Region Estimate Overlay")
            st.image(
                flood_est.overlay_rgb,
                caption=(
                    f"Water-like region coverage: {flood_est.water_coverage_pct:.2f}% "
                    f"(severity index {flood_est.severity_score:.2f}). "
                    f"WARNING: {FLOOD_DISCLAIMER}. Never interpret as proof of damage."
                ),
                alt=(
                    f"Heuristic floodwater mask overlay highlighting approximately "
                    f"{flood_est.water_coverage_pct:.1f}% water-like pixels; not a validated model."
                ),
                width="stretch",
            )

        st.markdown("#### Detection Records Table (SIMULATED PLACEMENT)")
        st.caption(
            "Documented coordinate rule: bounding-box centres are linearly offset around "
            f"({centre_lat:.4f}, {centre_lon:.4f}) within ±0.015°. Tagged geolocation_method='approximate' "
            "and SIMULATED PLACEMENT — never verified GPS/UAV coordinates."
        )

        f1, f2, f3 = st.columns(3)
        with f1:
            classes = sorted(records_df["class"].unique().tolist()) if not records_df.empty else []
            sel_classes = st.multiselect("Filter by class", options=classes, default=classes)
        with f2:
            zones = sorted(records_df["zone_id"].unique().tolist()) if not records_df.empty else []
            sel_zones = st.multiselect("Filter by zone", options=zones, default=zones)
        with f3:
            sort_col = st.selectbox(
                "Sort records by",
                options=["confidence", "class", "zone_id", "detection_id"],
                index=0,
            )

        if not records_df.empty:
            filtered_df = records_df[
                records_df["class"].isin(sel_classes) & records_df["zone_id"].isin(sel_zones)
            ].sort_values(by=sort_col, ascending=(sort_col != "confidence"))
            st.dataframe(filtered_df, width="stretch", hide_index=True)
        else:
            st.warning("No detections above current confidence threshold.")

    # 3. MAP TAB
    with tabs[2]:
        st.markdown("### Interactive Earth-Observation & Disaster Map")
        st.caption(
            "Toggle Satellite Imagery, Street Map, Flood Zones (SIMULATED), Blocked Roads (SIMULATED), "
            "Damaged Buildings (SIMULATED), Emergency Facilities (SIMULATED), and Detection markers. "
            "© OpenStreetMap contributors."
        )
        full_map = build_disaster_map(centre_lat, centre_lon, records, priorities)
        st_folium(
            full_map,
            height=560,
            use_container_width=True,
            returned_objects=[],
            key="main_folium_map",
        )

        st.markdown("#### Accessible Text & Table Alternative for Map Markers")
        st.caption(
            "Screen-reader and keyboard-accessible summary of all mapped markers "
            "(all coordinates are SIMULATED PLACEMENT, approximate)."
        )
        if not records_df.empty:
            zone_tier_map = {z.zone_id: f"{TIER_STYLES[z.tier]['shape']} {z.tier}" for z in priorities}
            alt_df = records_df[
                [
                    "detection_id",
                    "class",
                    "confidence",
                    "zone_id",
                    "lat",
                    "lon",
                    "geolocation_method",
                    "location_uncertainty_m",
                    "data_provenance",
                ]
            ].copy()
            alt_df.insert(3, "priority_tier", alt_df["zone_id"].map(zone_tier_map))
            alt_df["placement_label"] = "SIMULATED PLACEMENT"
            st.dataframe(alt_df, width="stretch", hide_index=True)
        else:
            st.info("No detection markers are currently placed on the map.")

    # 4. PRIORITY TAB
    with tabs[3]:
        st.markdown("### Weighted Priority Scoring & Provisional Allocation")
        st.caption(
            "Adjust factor weights below (automatically normalised to 100%). "
            "Tiers: Critical 80–100 · High 60–79 · Medium 40–59 · Low 0–39."
        )

        w_cols = st.columns(5)
        with w_cols[0]:
            w_people = st.slider("People (%)", 0, 100, st.session_state.weights["people"], 5)
        with w_cols[1]:
            w_flood = st.slider(
                "Flood severity (%)", 0, 100, st.session_state.weights["flood_severity"], 5
            )
        with w_cols[2]:
            w_road = st.slider(
                "Road access [SIM] (%)",
                0,
                100,
                st.session_state.weights["road_accessibility"],
                5,
            )
        with w_cols[3]:
            w_fac = st.slider(
                "Facility prox. [SIM] (%)",
                0,
                100,
                st.session_state.weights["facility_proximity"],
                5,
            )
        with w_cols[4]:
            w_res = st.slider(
                "Resource limits [SIM] (%)",
                0,
                100,
                st.session_state.weights["resource_constraints"],
                5,
            )

        new_weights = {
            "people": w_people,
            "flood_severity": w_flood,
            "road_accessibility": w_road,
            "facility_proximity": w_fac,
            "resource_constraints": w_res,
        }
        if new_weights != st.session_state.weights:
            st.session_state.weights = new_weights
            st.rerun()

        norm_w = normalise_weights({k: float(v) for k, v in new_weights.items()})
        st.caption(
            "Effective normalised weights: "
            + ", ".join(f"{k.replace('_', ' ')} {v * 100:.0f}%" for k, v in norm_w.items())
            + f" (default baseline: {int(DEFAULT_WEIGHTS['people']*100)}/"
            f"{int(DEFAULT_WEIGHTS['flood_severity']*100)}/"
            f"{int(DEFAULT_WEIGHTS['road_accessibility']*100)}/"
            f"{int(DEFAULT_WEIGHTS['facility_proximity']*100)}/"
            f"{int(DEFAULT_WEIGHTS['resource_constraints']*100)}%)."
        )

        st.markdown("#### Zone Score Breakdown (3 SIMULATED Zones)")
        for zp in priorities:
            st_info = TIER_STYLES[zp.tier]
            with st.expander(
                f"{st_info['shape']} {zp.display_name} — {zp.tier} ({zp.score:.1f}/100)",
                expanded=True,
            ):
                st.write(zp.reason)
                bd_rows = [
                    {
                        "Factor": "People detected (frame cue)",
                        "Provenance": det_result.data_provenance,
                        "Normalised (0-1)": zp.factors["people"],
                        "Weighted Pts": zp.weighted_contributions["people"],
                    },
                    {
                        "Factor": "Flood severity (heuristic mask)",
                        "Provenance": "heuristic estimate",
                        "Normalised (0-1)": zp.factors["flood_severity"],
                        "Weighted Pts": zp.weighted_contributions["flood_severity"],
                    },
                    {
                        "Factor": "Road accessibility blockages",
                        "Provenance": "SIMULATED",
                        "Normalised (0-1)": zp.factors["road_accessibility"],
                        "Weighted Pts": zp.weighted_contributions["road_accessibility"],
                    },
                    {
                        "Factor": "Critical-facility proximity",
                        "Provenance": "SIMULATED",
                        "Normalised (0-1)": zp.factors["facility_proximity"],
                        "Weighted Pts": zp.weighted_contributions["facility_proximity"],
                    },
                    {
                        "Factor": "Resource constraints",
                        "Provenance": "SIMULATED",
                        "Normalised (0-1)": zp.factors["resource_constraints"],
                        "Weighted Pts": zp.weighted_contributions["resource_constraints"],
                    },
                ]
                st.dataframe(bd_rows, width="stretch", hide_index=True)

        st.markdown("#### Provisional Resource Allocation (SIMULATED inventory, provisional, human review required)")
        inv_col, alloc_col = st.columns([1.0, 1.6], gap="medium")
        with inv_col:
            st.markdown("**Simulated Available Inventory**")
            st.dataframe(SIMULATED_RESOURCE_INVENTORY, width="stretch", hide_index=True)
        with alloc_col:
            st.markdown("**Provisional Deployment Suggestions**")
            st.dataframe(deployments, width="stretch", hide_index=True)

    # 5. EXPORT TAB
    with tabs[4]:
        st.markdown("### Export Field Records, GeoJSON & Incident Summary")
        st.caption(
            "All exports retain provenance metadata (`data_provenance`, `geolocation_method='approximate'`, "
            "`location_uncertainty_m`, and `SIMULATED PLACEMENT` notices)."
        )

        csv_bytes = records_to_csv_bytes(records)
        geojson_bytes = records_to_geojson_bytes(records, centre_lat, centre_lon, DEMO_REGION)
        summary_text = build_incident_summary_text(
            session_id=st.session_state.session_id,
            region_name=DEMO_REGION,
            centre_lat=centre_lat,
            centre_lon=centre_lon,
            model_status=det_result.status_note,
            flood_coverage_pct=flood_est.water_coverage_pct,
            records=records,
            priorities=priorities,
            deployments=deployments,
        )

        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "Download CSV Records",
                data=csv_bytes,
                file_name=f"gaiavox_detections_{st.session_state.session_id}.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "Download GeoJSON ([lon, lat])",
                data=geojson_bytes,
                file_name=f"gaiavox_detections_{st.session_state.session_id}.geojson",
                mime="application/geo+json",
                width="stretch",
            )
        with dl3:
            st.download_button(
                "Download Incident Summary (.txt)",
                data=summary_text.encode("utf-8"),
                file_name=f"gaiavox_summary_{st.session_state.session_id}.txt",
                mime="text/plain",
                width="stretch",
            )

        with st.expander("Preview Incident Summary", expanded=True):
            st.code(summary_text, language="text")

        with st.expander("Preview GeoJSON Payload"):
            st.json(records_to_geojson(records, centre_lat, centre_lon, DEMO_REGION))

    # 6. ABOUT / LIMITATIONS TAB
    with tabs[5]:
        st.markdown("### About GAIAVOX & Honest System Limitations")
        st.markdown(
            """
            **GAIAVOX** is a prototype flood disaster assessment and response decision-support
            dashboard built for **PromptWars × TechSpark**.

            #### What is Real vs. Simulated / Heuristic
            - **Real:** Upload validation (type, size, EXIF-safe decode), CPU object detection via
              YOLOv8n ONNX (when downloadable) or OpenCV HOG person detection, deterministic weighted
              scoring, RFC 7946 `[lon, lat]` GeoJSON export, CSV export, and text summary generation.
            - **Heuristic:** Flood-region water mask uses HSV/LAB colour and Sobel gradient smoothness
              cues (`Heuristic estimate, not a validated model`).
            - **Simulated:** Map coordinates (`SIMULATED PLACEMENT` offset around Chennai centre),
              3 response zones, road blockage / damaged building / facility proxies, resource inventory,
              and Tier 3 demo detections when used.

            #### Explicit Non-Claims
            - Does **not** perform automatic UAV georeferencing from EXIF/telemetry metadata.
            - Does **not** integrate live satellite/SAR feeds, NavIC, or NMEA streams.
            - Does **not** claim edge deployment or the 10 m geolocation accuracy target.
            - Does **not** use an LLM or external paid APIs; explanations are deterministic templates.
            """
        )


if __name__ == "__main__":
    main()
