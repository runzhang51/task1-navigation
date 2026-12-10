def prompt_for(instruction):
    return (
        f"Navigation task: {instruction}\n"
        "Use the current camera image to choose your next action. "
        "Move FORWARD by 25 centimeters, turn LEFT or RIGHT by 90 degrees, "
        "or STOP if you are already within one meter of the target. "
        "If it is out of view, turn to look for it. Reply with only one word: "
        "FORWARD, LEFT, RIGHT, or STOP."
    )


class Strategy:
    def reset(self):
        pass

    def act(self, observation, history, model_client):
        return model_client.generate(observation.rgb, prompt_for(observation.instruction))
