"""
example_surreal_winkler.py

End-to-end prototype:
1. Solve a beam using winkler.py.
2. Store project/model/load/run/result metadata in SurrealDB.

Run:
    pip install surrealdb numpy
    surreal start --user root --pass root memory
    python example_surreal_winkler.py
"""

from winkler import WinklerBeam
from surreal_store import SurrealSettings, WinklerSurrealStore


def main() -> None:
    length_m = 10.0
    EI_Nm2 = 30e6
    k_N_per_m2 = 5e6
    n_nodes = 201

    beam = WinklerBeam(
        length=length_m,
        EI=EI_Nm2,
        k=k_N_per_m2,
        n=n_nodes,
        left="pinned",
        right="pinned",
    )
    beam.add_point_load(P=100e3, x=5.0)
    result = beam.solve()

    settings = SurrealSettings(
        url="ws://localhost:8000",
        namespace="winklerbeam",
        database="studio",
        username="root",
        password="root",
    )

    with WinklerSurrealStore(settings) as store:
        store.setup_schema()

        project = store.create_project(
            name="Demo: simply supported Winkler beam",
            site="Prototype",
            description="Midspan point load on a beam on Winkler foundation.",
            tags=["winkler", "finite-difference", "demo"],
        )

        beam_model = store.create_beam_model(
            project_id=project["id"],
            name="Beam B1",
            length_m=length_m,
            EI_Nm2=EI_Nm2,
            n_nodes=n_nodes,
            left_support="pinned",
            right_support="pinned",
        )

        foundation = store.create_foundation_model(
            beam_id=beam_model["id"],
            model_type="winkler",
            winkler_k_N_per_m2=k_N_per_m2,
        )

        load_case = store.create_load_case(
            beam_id=beam_model["id"],
            name="LC1: midspan point load",
            load_type="static_point_load",
            point_loads=[{"P_N": 100e3, "x_m": 5.0}],
        )

        run = store.create_solver_run(
            beam_id=beam_model["id"],
            foundation_id=foundation["id"],
            load_case_id=load_case["id"],
            input_snapshot={
                "length_m": length_m,
                "EI_Nm2": EI_Nm2,
                "k_N_per_m2": k_N_per_m2,
                "n_nodes": n_nodes,
                "left_support": "pinned",
                "right_support": "pinned",
                "point_loads": [{"P_N": 100e3, "x_m": 5.0}],
            },
        )

        result_record = store.save_result_set(
            run_id=run["id"],
            solver_result=result,
            report_uri=None,
        )

        print("Stored WinklerBeam Studio records")
        print("project:", project["id"])
        print("beam_model:", beam_model["id"])
        print("foundation:", foundation["id"])
        print("load_case:", load_case["id"])
        print("solver_run:", run["id"])
        print("result_set:", result_record["id"])
        print("metrics:", result_record["metrics"])


if __name__ == "__main__":
    main()
