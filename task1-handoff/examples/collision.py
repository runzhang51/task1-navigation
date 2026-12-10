from nav.strategies.fixed import Strategy as FixedSequence


class Strategy(FixedSequence):
    def __init__(self):
        super().__init__(["FORWARD", "LEFT", "FORWARD", "STOP", "RIGHT"])
