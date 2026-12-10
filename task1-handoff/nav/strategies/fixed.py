class Strategy:
    def __init__(self, actions=None):
        self.actions = actions if actions is not None else ["RIGHT", "LEFT", "FORWARD", "STOP"]

    def reset(self):
        self.remaining = iter(self.actions)

    def act(self, observation, history, model_client):
        return next(self.remaining, "STOP")
