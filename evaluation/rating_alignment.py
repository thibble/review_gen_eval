"""Rating alignment evaluator: measures rating agreement with human reviewers."""

from statistics import mean

from data.schema import GeneratedReview, Paper
from evaluation.base import AbstractEvaluator, EvaluationResult

# Decision threshold: ratings >= this are "accept"
DECISION_THRESHOLD = 5.5


class RatingAlignmentEvaluator(AbstractEvaluator):
    """Evaluates how well generated ratings align with human ratings.

    Metrics:
    - Exact Match (EM): % where generated rating matches at least one human
    - Mean Absolute Error (MAE): Average distance from human average
    - Rating Bias: Mean difference (positive = too generous)
    - Decision Accuracy: % correct accept/reject predictions
    """

    name = "rating_alignment"

    def evaluate(
        self, papers: list[Paper], generated_reviews: dict[str, list[GeneratedReview]]
    ) -> EvaluationResult:
        """Evaluate rating alignment for all strategies.

        Args:
            papers: Papers with human reviews
            generated_reviews: Strategy name -> list of generated reviews

        Returns:
            EvaluationResult with metrics per strategy
        """
        # Build paper lookup
        papers_by_id = {p.id: p for p in papers}

        metrics = {}
        per_paper = []

        for strategy, reviews in generated_reviews.items():
            exact_matches = []
            absolute_errors = []
            decision_correct = []
            all_gen_ratings = []
            all_human_ratings = []

            for review in reviews:
                paper = papers_by_id.get(review.paper_id)
                if not paper or not paper.reviews:
                    continue

                human_ratings = [r.recommendation for r in paper.reviews]
                gen_rating = review.rating

                # Exact Match: does gen match ANY human?
                exact_matches.append(gen_rating in human_ratings)

                # MAE: distance from human average
                human_avg = mean(human_ratings)
                absolute_errors.append(abs(gen_rating - human_avg))

                # Decision accuracy
                predicted_accept = gen_rating >= DECISION_THRESHOLD
                actual_accept = paper.decision == "accepted"
                decision_correct.append(predicted_accept == actual_accept)

                all_gen_ratings.append(gen_rating)
                all_human_ratings.extend(human_ratings)

                per_paper.append(
                    {
                        "paper_id": paper.id,
                        "strategy": strategy,
                        "gen_rating": gen_rating,
                        "human_ratings": human_ratings,
                        "human_avg": human_avg,
                        "exact_match": gen_rating in human_ratings,
                        "abs_error": abs(gen_rating - human_avg),
                        "decision_correct": predicted_accept == actual_accept,
                    }
                )

            if exact_matches:  # Avoid division by zero
                metrics[strategy] = {
                    "exact_match_pct": mean(exact_matches) * 100,
                    "mae": mean(absolute_errors),
                    "rating_bias": mean(all_gen_ratings) - mean(all_human_ratings),
                    "decision_accuracy_pct": mean(decision_correct) * 100,
                    "generated_mean": mean(all_gen_ratings),
                    "human_mean": mean(all_human_ratings),
                    "n_papers": len(exact_matches),
                }

        return EvaluationResult(
            method=self.name,
            metrics=metrics,
            per_paper_results=per_paper,
        )

