class RelevancePolicy:

    def __init__(
        self,
        strong_threshold=0.80,
        related_threshold=0.45
    ):

        if not (
            0 <= related_threshold
            < strong_threshold <= 1
        ):
            raise ValueError(
                "Invalid relevance thresholds"
            )

        self.strong_threshold = strong_threshold
        self.related_threshold = related_threshold

    def assess(self, score):

        if score >= self.strong_threshold:
            return "STRONG_MATCH"

        if score >= self.related_threshold:
            return "RELATED_MATCH"

        return "INSUFFICIENT_MATCH"