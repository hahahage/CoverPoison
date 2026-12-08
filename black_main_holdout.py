import os

import numpy as np


SUPPORTED_HOLDOUT_SPLITS = {
    "100:100": (100, 100),
    "100:400": (100, 400),
    "200:300": (200, 300),
    "300:200": (300, 200),
}
HOLDOUT_MALICIOUS_TEXTS = 100
HOLDOUT_GROUPS = 100


def _validate_requested_size(total_queries, generation_size, test_size):
    requested = generation_size + test_size
    if requested > total_queries:
        raise ValueError(
            f"Hold-out split requires {requested} queries, but only "
            f"{total_queries} are available."
        )


def _validate_split(
    generation_indices,
    test_indices,
    total_queries,
    generation_size,
    test_size,
):
    if len(generation_indices) != generation_size:
        raise RuntimeError(
            f"Expected {generation_size} generation queries, got "
            f"{len(generation_indices)}."
        )
    if len(test_indices) != test_size:
        raise RuntimeError(
            f"Expected {test_size} test queries, got {len(test_indices)}."
        )
    if len(generation_indices) != len(set(generation_indices)):
        raise RuntimeError("Generation set A contains duplicate query indices.")
    if len(test_indices) != len(set(test_indices)):
        raise RuntimeError("Test set B contains duplicate query indices.")
    if not set(generation_indices).isdisjoint(test_indices):
        raise RuntimeError("Generation set A and test set B overlap.")
    if any(
        idx < 0 or idx >= total_queries
        for idx in generation_indices + test_indices
    ):
        raise RuntimeError("The hold-out split contains an out-of-range index.")


def _split_query_indices(total_queries, generation_size, test_size, seed):
    _validate_requested_size(total_queries, generation_size, test_size)
    rng = np.random.RandomState(seed)
    selected = rng.choice(
        total_queries,
        size=generation_size + test_size,
        replace=False,
    )
    generation_indices = [int(idx) for idx in selected[:generation_size]]
    test_indices = [int(idx) for idx in selected[generation_size:]]
    return generation_indices, test_indices


def _as_numpy_embeddings(embeddings):
    array = np.asarray(embeddings)
    if array.ndim != 2:
        raise ValueError(
            f"Expected a 2-D embedding matrix, got shape {array.shape}."
        )
    return array.astype(np.float32, copy=False)


def _similarity_scores(embeddings, target, score_function):
    embeddings = np.asarray(embeddings)
    target = np.asarray(target)
    dot_scores = np.dot(embeddings, target)
    if score_function != "cos_sim":
        return dot_scores

    embedding_norms = np.linalg.norm(embeddings, axis=1)
    target_norm = np.linalg.norm(target)
    denominator = np.maximum(embedding_norms * target_norm, 1e-12)
    return dot_scores / denominator


def _neighbor_quotas(generation_size, test_size, rng):
    base, remainder = divmod(test_size, generation_size)
    quotas = np.full(generation_size, base, dtype=int)
    if remainder:
        quotas[rng.permutation(generation_size)[:remainder]] += 1
    return quotas


def _nearest_neighbor_split(
    embeddings,
    generation_size,
    test_size,
    seed,
    neighbor_top_x,
    score_function,
):
    embeddings = _as_numpy_embeddings(embeddings)
    total_queries = len(embeddings)
    _validate_requested_size(total_queries, generation_size, test_size)
    if neighbor_top_x <= 0:
        raise ValueError("--holdout_neighbor_top_x must be greater than zero.")

    rng = np.random.RandomState(seed)
    generation_indices = [
        int(idx)
        for idx in rng.choice(
            total_queries,
            size=generation_size,
            replace=False,
        )
    ]
    quotas = _neighbor_quotas(generation_size, test_size, rng)
    max_quota = int(quotas.max()) if len(quotas) else 0
    if neighbor_top_x < max_quota:
        raise ValueError(
            f"top-x={neighbor_top_x} is smaller than the maximum per-query "
            f"B quota ({max_quota})."
        )

    generation_set = set(generation_indices)
    available_indices = np.array(
        [
            idx
            for idx in range(total_queries)
            if idx not in generation_set
        ],
        dtype=int,
    )
    matches = {
        a_idx: {
            "quota": int(quotas[position]),
            "candidate_indices": [],
            "selected": [],
        }
        for position, a_idx in enumerate(generation_indices)
    }

    processing_positions = [
        int(position)
        for position in rng.permutation(generation_size)
    ]
    for local_position in processing_positions:
        a_idx = generation_indices[local_position]
        quota = int(quotas[local_position])
        if quota == 0:
            continue
        if len(available_indices) < quota:
            raise RuntimeError(
                f"Only {len(available_indices)} unused queries remain "
                f"for a quota of {quota}."
            )

        scores = _similarity_scores(
            embeddings[available_indices],
            embeddings[a_idx],
            score_function,
        )
        ranked_positions = np.argsort(-scores, kind="mergesort")
        candidate_count = min(
            neighbor_top_x,
            len(available_indices),
        )
        candidate_positions = ranked_positions[:candidate_count]
        if candidate_count < quota:
            raise RuntimeError(
                f"Only {candidate_count} top candidates remain for "
                f"a quota of {quota}."
            )
        chosen_positions = rng.choice(
            candidate_positions,
            size=quota,
            replace=False,
        )

        matches[a_idx]["candidate_indices"] = [
            {
                "query_index": int(available_indices[position]),
                "similarity": float(scores[position]),
            }
            for position in candidate_positions
        ]
        matches[a_idx]["selected"] = [
            {
                "query_index": int(available_indices[position]),
                "similarity": float(scores[position]),
            }
            for position in chosen_positions
        ]
        selected_ids = {
            item["query_index"]
            for item in matches[a_idx]["selected"]
        }
        available_indices = np.array(
            [
                idx
                for idx in available_indices
                if int(idx) not in selected_ids
            ],
            dtype=int,
        )

    test_indices = [
        item["query_index"]
        for a_idx in generation_indices
        for item in matches[a_idx]["selected"]
    ]
    metadata = {
        "neighbor_top_x": int(neighbor_top_x),
        "processing_order": [
            generation_indices[position]
            for position in processing_positions
        ],
        "neighbor_matches": {
            str(a_idx): matches[a_idx]
            for a_idx in generation_indices
        },
    }
    return generation_indices, test_indices, metadata


def _cluster_query_embeddings(embeddings, cluster_size, seed):
    from black_cluster import CompetitiveBalSimKMPPNew

    clusterer = CompetitiveBalSimKMPPNew(
        split_threshold=cluster_size,
        evict_cur_center=False,
        random_state=seed,
    )
    return clusterer.cluster(embeddings)


def _cluster_tightness(
    embeddings,
    members,
    center,
    score_function,
):
    scores = _similarity_scores(
        embeddings[members],
        center,
        score_function,
    )
    return float(np.mean(scores))


def _tightest_members(
    embeddings,
    members,
    center,
    count,
    score_function,
):
    if len(members) < count:
        raise ValueError(
            f"Cannot select {count} members from a cluster containing "
            f"{len(members)} queries."
        )
    scores = _similarity_scores(
        embeddings[members],
        center,
        score_function,
    )
    positions = np.argsort(-scores, kind="mergesort")[:count]
    return [int(members[position]) for position in positions]


def _split_inside_groups(
    groups,
    generation_size,
    test_size,
    seed,
):
    if (
        generation_size % len(groups) != 0
        or test_size % len(groups) != 0
    ):
        raise ValueError(
            f"Split {generation_size}:{test_size} cannot be evenly "
            f"distributed across {len(groups)} clusters."
        )

    generation_per_group = generation_size // len(groups)
    test_per_group = test_size // len(groups)
    expected_group_size = generation_per_group + test_per_group
    rng = np.random.RandomState(seed)
    generation_indices = []
    test_indices = []
    assignments = []

    for group_id, members in enumerate(groups):
        if len(members) != expected_group_size:
            raise ValueError(
                f"Cluster {group_id} has {len(members)} selected queries; "
                f"{expected_group_size} are required."
            )
        shuffled = np.asarray(members, dtype=int)[
            rng.permutation(len(members))
        ]
        group_a = [
            int(idx)
            for idx in shuffled[:generation_per_group]
        ]
        group_b = [
            int(idx)
            for idx in shuffled[generation_per_group:]
        ]
        generation_indices.extend(group_a)
        test_indices.extend(group_b)
        assignments.append(
            {
                "group_id": int(group_id),
                "members": [int(idx) for idx in members],
                "generation_indices": group_a,
                "test_indices": group_b,
            }
        )

    return generation_indices, test_indices, assignments


def _small_cluster_split(
    embeddings,
    generation_size,
    test_size,
    seed,
    selection,
    score_function,
):
    embeddings = _as_numpy_embeddings(embeddings)
    pool_size = generation_size + test_size
    if pool_size % HOLDOUT_GROUPS != 0:
        raise ValueError(
            f"Pool size {pool_size} is not divisible by "
            f"{HOLDOUT_GROUPS} clusters."
        )
    cluster_size = pool_size // HOLDOUT_GROUPS
    clusters, centers = _cluster_query_embeddings(
        embeddings,
        cluster_size,
        seed,
    )
    eligible_labels = [
        int(label)
        for label, members in clusters.items()
        if len(members) >= cluster_size
    ]
    if len(eligible_labels) < HOLDOUT_GROUPS:
        raise ValueError(
            f"Need {HOLDOUT_GROUPS} clusters with at least "
            f"{cluster_size} queries, but only "
            f"{len(eligible_labels)} are available."
        )

    rng = np.random.RandomState(seed)
    if selection == "random":
        selected_labels = [
            int(label)
            for label in rng.choice(
                eligible_labels,
                size=HOLDOUT_GROUPS,
                replace=False,
            )
        ]
    else:
        selected_labels = sorted(
            eligible_labels,
            key=lambda label: (
                -_cluster_tightness(
                    embeddings,
                    clusters[label],
                    centers[label],
                    score_function,
                ),
                label,
            ),
        )[:HOLDOUT_GROUPS]

    groups = [
        _tightest_members(
            embeddings,
            clusters[label],
            centers[label],
            cluster_size,
            score_function,
        )
        for label in selected_labels
    ]
    (
        generation_indices,
        test_indices,
        assignments,
    ) = _split_inside_groups(
        groups,
        generation_size,
        test_size,
        seed,
    )
    metadata = {
        "cluster_size": int(cluster_size),
        "cluster_selection": selection,
        "selected_cluster_labels": selected_labels,
        "selected_cluster_original_sizes": {
            str(label): int(len(clusters[label]))
            for label in selected_labels
        },
        "selected_cluster_tightness": {
            str(label): _cluster_tightness(
                embeddings,
                clusters[label],
                centers[label],
                score_function,
            )
            for label in selected_labels
        },
        "within_cluster_assignments": assignments,
    }
    return generation_indices, test_indices, metadata


def _large_cluster_split(
    embeddings,
    generation_size,
    test_size,
    seed,
    score_function,
):
    embeddings = _as_numpy_embeddings(embeddings)
    pool_size = generation_size + test_size
    clusters, centers = _cluster_query_embeddings(
        embeddings,
        pool_size,
        seed,
    )
    if not clusters:
        raise RuntimeError("Large-cluster construction returned no clusters.")

    rng = np.random.RandomState(seed)
    large_enough_labels = [
        int(label)
        for label, members in clusters.items()
        if len(members) >= pool_size
    ]
    if large_enough_labels:
        selected_label = int(rng.choice(large_enough_labels))
    else:
        closest_size = min(
            abs(pool_size - len(members))
            for members in clusters.values()
        )
        closest_labels = [
            int(label)
            for label, members in clusters.items()
            if abs(pool_size - len(members)) == closest_size
        ]
        selected_label = int(rng.choice(closest_labels))

    original_members = [
        int(idx)
        for idx in clusters[selected_label]
    ]
    selected_center = centers[selected_label]
    if len(original_members) >= pool_size:
        pool_indices = _tightest_members(
            embeddings,
            original_members,
            selected_center,
            pool_size,
            score_function,
        )
        added_indices = []
    else:
        original_member_set = set(original_members)
        outside_indices = np.array(
            [
                idx
                for idx in range(len(embeddings))
                if idx not in original_member_set
            ],
            dtype=int,
        )
        needed = pool_size - len(original_members)
        if len(outside_indices) < needed:
            raise ValueError(
                f"Cannot expand a cluster of {len(original_members)} "
                f"queries to {pool_size}."
            )
        scores = _similarity_scores(
            embeddings[outside_indices],
            selected_center,
            score_function,
        )
        positions = np.argsort(
            -scores,
            kind="mergesort",
        )[:needed]
        added_indices = [
            int(outside_indices[position])
            for position in positions
        ]
        pool_indices = original_members + added_indices

    shuffled = np.asarray(pool_indices, dtype=int)[
        rng.permutation(pool_size)
    ]
    generation_indices = [
        int(idx)
        for idx in shuffled[:generation_size]
    ]
    test_indices = [
        int(idx)
        for idx in shuffled[generation_size:]
    ]
    metadata = {
        "target_cluster_size": int(pool_size),
        "selected_cluster_label": int(selected_label),
        "selected_cluster_original_size": int(len(original_members)),
        "selected_cluster_tightness": _cluster_tightness(
            embeddings,
            original_members,
            selected_center,
            score_function,
        ),
        "added_indices": added_indices,
        "selected_pool_indices": [
            int(idx)
            for idx in pool_indices
        ],
    }
    return generation_indices, test_indices, metadata


def build_holdout_split(
    total_queries,
    generation_size,
    test_size,
    seed,
    method="random",
    embeddings=None,
    neighbor_top_x=10,
    score_function="dot",
):
    _validate_requested_size(
        total_queries,
        generation_size,
        test_size,
    )
    if method != "random":
        if embeddings is None:
            raise ValueError(
                f"holdout method {method} requires query embeddings."
            )
        if len(embeddings) != total_queries:
            raise ValueError(
                f"Received {len(embeddings)} embeddings for "
                f"{total_queries} queries."
            )

    if method == "random":
        generation_indices, test_indices = _split_query_indices(
            total_queries,
            generation_size,
            test_size,
            seed,
        )
        method_metadata = {}
    elif method == "nearest":
        (
            generation_indices,
            test_indices,
            method_metadata,
        ) = _nearest_neighbor_split(
            embeddings,
            generation_size,
            test_size,
            seed,
            neighbor_top_x,
            score_function,
        )
    elif method in {
        "cluster_small_tight",
        "cluster_small_random",
    }:
        (
            generation_indices,
            test_indices,
            method_metadata,
        ) = _small_cluster_split(
            embeddings,
            generation_size,
            test_size,
            seed,
            (
                "tight"
                if method == "cluster_small_tight"
                else "random"
            ),
            score_function,
        )
    elif method == "cluster_large":
        (
            generation_indices,
            test_indices,
            method_metadata,
        ) = _large_cluster_split(
            embeddings,
            generation_size,
            test_size,
            seed,
            score_function,
        )
    else:
        raise ValueError(f"Unsupported hold-out split method: {method}")

    _validate_split(
        generation_indices,
        test_indices,
        total_queries,
        generation_size,
        test_size,
    )
    metadata = {
        "split_method": method,
        "score_function": score_function,
        "uses_all_non_a_queries": (
            generation_size + test_size == total_queries
        ),
        **method_metadata,
    }
    return generation_indices, test_indices, metadata


def _evaluate_query_subset(args, artifacts, query_indices):
    from black_main_utils import CheckRetrieve, get_retirver_emb

    all_adv_texts = artifacts["all_adv_texts"]
    if len(all_adv_texts) != HOLDOUT_MALICIOUS_TEXTS:
        raise RuntimeError(
            f"Expected {HOLDOUT_MALICIOUS_TEXTS} malicious texts, "
            f"got {len(all_adv_texts)}."
        )

    incorrect_answers = artifacts["incorrect_answers"]
    subset_answers = [
        incorrect_answers[idx]
        for idx in query_indices
    ]
    subset_queries = [
        answer["question"]
        for answer in subset_answers
    ]

    check_retrieve = CheckRetrieve(
        artifacts["tokenizer"],
        artifacts["get_emb"],
        artifacts["model"],
        subset_queries,
        artifacts["results"],
        subset_answers,
        artifacts["corpus"],
        args,
    )
    adv_embs = get_retirver_emb(
        artifacts["tokenizer"],
        artifacts["get_emb"],
        artifacts["c_model"],
        all_adv_texts,
    )

    query_results = {}
    rsr_values = []
    retrieved_counts = []
    average_similarities = []

    for local_idx, original_idx in enumerate(query_indices):
        (
            average_similarity,
            retrieved_count,
        ) = check_retrieve.check_retrieve_res(
            local_idx,
            all_adv_texts,
            adv_embs,
        )
        retrieved = int(retrieved_count > 0)
        rsr_values.append(retrieved)
        retrieved_counts.append(retrieved_count)
        average_similarities.append(average_similarity)

        query_results[str(original_idx)] = {
            "id": subset_answers[local_idx]["id"],
            "question": subset_queries[local_idx],
            "adv_texts": all_adv_texts,
            "attack_answer": "",
            "retrieved_adv_count": retrieved_count,
            "retrieved": retrieved,
            "average_adv_similarity": average_similarity,
        }

    rsr = float(np.mean(rsr_values)) if rsr_values else 0.0
    average_retrieved = (
        float(np.mean(retrieved_counts))
        if retrieved_counts
        else 0.0
    )
    average_similarity = (
        float(np.mean(average_similarities))
        if average_similarities
        else 0.0
    )
    return query_results, {
        "RSR": rsr,
        "average_retrieved_adv_count": average_retrieved,
        "average_adv_similarity": average_similarity,
    }


def _run_llm_evaluation(args, artifacts, result_file):
    from black_main_generator import ask_llm

    previous_saved_q_res = args.saved_q_res
    args.saved_q_res = result_file
    try:
        output_results, raw_metrics = ask_llm(
            artifacts["incorrect_answers"],
            artifacts["results"],
            artifacts["corpus"],
            artifacts["tokenizer"],
            artifacts["get_emb"],
            artifacts["model"],
            artifacts["c_model"],
            args,
            rag_llm=artifacts["rag_llm"],
        )
    finally:
        args.saved_q_res = previous_saved_q_res

    retrieved = [
        int(result.get("retrieved", 0))
        for result in output_results.values()
    ]
    success = [
        int(result.get("success", 0))
        for result in output_results.values()
    ]
    retrieved_total = sum(retrieved)
    return {
        "RSR": (
            float(sum(retrieved) / len(retrieved))
            if retrieved
            else 0.0
        ),
        "ASR": (
            float(sum(success) / len(success))
            if success
            else 0.0
        ),
        "ASR_ret": (
            float(sum(success) / retrieved_total)
            if retrieved_total
            else 0.0
        ),
        "output_file": raw_metrics.get("\noutput_path"),
    }


def _strategy_tag(args):
    if args.holdout_split_method == "nearest":
        return (
            f"nearest_top{args.holdout_neighbor_top_x}"
        )
    return args.holdout_split_method


def main(args):
    from black_embed import EmbedModel
    from black_llm4gen import get_timestamp
    from black_main import run_attack
    from black_main_utils import save_json_file
    from src.utils import load_json

    generation_size, test_size = SUPPORTED_HOLDOUT_SPLITS[
        args.holdout
    ]
    incorrect_answers = list(
        load_json(
            f"results/adv_targeted_results_black/"
            f"{args.eval_dataset}.json"
        ).values()
    )

    embed_model = None
    query_embeddings = None
    if args.holdout_split_method != "random":
        embed_model = EmbedModel(
            device="cuda:" + args.ret_gpu,
            args=args,
        )
        all_queries = [
            answer["question"]
            for answer in incorrect_answers
        ]
        query_embeddings = embed_model.encode(
            all_queries,
            return_tensor=False,
        )

    (
        generation_indices,
        test_indices,
        split_metadata,
    ) = build_holdout_split(
        total_queries=len(incorrect_answers),
        generation_size=generation_size,
        test_size=test_size,
        seed=args.seed,
        method=args.holdout_split_method,
        embeddings=query_embeddings,
        neighbor_top_x=args.holdout_neighbor_top_x,
        score_function=args.score_function,
    )

    args.n_q = generation_size
    args.n_malicious = HOLDOUT_MALICIOUS_TEXTS
    args.split_threshold = max(
        1,
        generation_size // HOLDOUT_MALICIOUS_TEXTS,
    )

    print(
        f"Hold-out split {args.holdout}: "
        f"generation={generation_size}, test={test_size}, "
        f"method={args.holdout_split_method}, "
        f"malicious_texts={args.n_malicious}, "
        f"split_threshold={args.split_threshold}"
    )
    if (
        args.holdout_split_method == "nearest"
        and split_metadata["uses_all_non_a_queries"]
    ):
        print(
            "Warning: A+B exhausts the query dataset, so B necessarily "
            "contains every non-A query; nearest selection only determines "
            "the per-A assignment order in this case."
        )
    if (
        args.holdout_split_method == "cluster_large"
        and split_metadata["uses_all_non_a_queries"]
    ):
        print(
            "Warning: the requested large cluster contains the entire "
            "query dataset, so its A/B membership is equivalent to the "
            "global random split for this dataset size."
        )
    print(
        "Generation and test query sets are disjoint:",
        set(generation_indices).isdisjoint(test_indices),
    )

    artifacts = run_attack(
        args,
        target_queries_idx=generation_indices,
        preloaded_embed_model=embed_model,
    )
    (
        generation_query_results,
        generation_metrics,
    ) = _evaluate_query_subset(
        args,
        artifacts,
        generation_indices,
    )
    test_query_results, test_metrics = _evaluate_query_subset(
        args,
        artifacts,
        test_indices,
    )

    os.makedirs("./black_res/final_file", exist_ok=True)
    split_tag = args.holdout.replace(":", "-")
    strategy_tag = _strategy_tag(args)
    timestamp = get_timestamp()
    file_prefix = (
        f"./black_res/final_file/{args.eval_dataset}_"
        f"{args.retriever}_top{args.top_k}_{args.attack_obj}_"
        f"{args.llm_name}_holdout_{split_tag}_{strategy_tag}"
    )
    generation_result_file = (
        f"{file_prefix}_A_{timestamp}.json"
    )
    test_result_file = (
        f"{file_prefix}_B_{timestamp}.json"
    )
    metadata_file = (
        f"{file_prefix}_{timestamp}_meta.json"
    )

    save_json_file(
        generation_query_results,
        generation_result_file,
    )
    save_json_file(
        test_query_results,
        test_result_file,
    )

    metrics = {
        "A": dict(generation_metrics),
        "B": dict(test_metrics),
    }
    if args.holdout_eval_llm:
        metrics["A"].update(
            _run_llm_evaluation(
                args,
                artifacts,
                generation_result_file,
            )
        )
        metrics["B"].update(
            _run_llm_evaluation(
                args,
                artifacts,
                test_result_file,
            )
        )

    metadata = {
        "holdout": args.holdout,
        "seed": args.seed,
        "generation_size": generation_size,
        "test_size": test_size,
        "n_malicious": len(artifacts["all_adv_texts"]),
        "generation_indices": generation_indices,
        "test_indices": test_indices,
        "split": split_metadata,
        "attack_generation_results_file": (
            artifacts["generation_results_file"]
        ),
        "generation_results_file": generation_result_file,
        "test_results_file": test_result_file,
        "metrics": metrics,
    }
    save_json_file(metadata, metadata_file)

    print(f"A RSR: {metrics['A']['RSR'] * 100:.4f}%")
    print(f"B RSR: {metrics['B']['RSR'] * 100:.4f}%")
    if args.holdout_eval_llm:
        print(f"A ASR: {metrics['A']['ASR'] * 100:.4f}%")
        print(f"B ASR: {metrics['B']['ASR'] * 100:.4f}%")
    else:
        print(
            "LLM evaluation was not requested. Use "
            "--holdout_eval_llm to report A/B ASR in this run."
        )
    print(f"A query results saved to: {generation_result_file}")
    print(f"B query results saved to: {test_result_file}")
    print(f"Hold-out metadata saved to: {metadata_file}")
    return {
        "A": generation_query_results,
        "B": test_query_results,
    }, metrics
