class Strategy:
    def reset(self):
        self.turned = False

    def act(self, observation, history, model_client):
        if self.turned:
            return "STOP"
        self.turned = True
        return "LEFT"
