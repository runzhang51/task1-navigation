def prompt_for(instruction):
    return (
        f"Navigation task: {instruction}\n"
        "Use the current camera image to choose your next action. "
        "Move FORWARD by 25 centimeters, turn LEFT or RIGHT by 90 degrees, or STOP. "
        "If the target is out of view, choose LEFT or RIGHT to search for it. "
        "Seeing the target does not mean you have reached it. "
        "Choose STOP only if the target is visible and the image clearly shows "
        "that you are within one meter of it. "
        "If it is visible but you are unsure how close you are, continue navigating: "
        "turn toward it or move FORWARD if the path ahead is clear. "
        "Reply with only one word: FORWARD, LEFT, RIGHT, or STOP."
    )


class Strategy:
    def reset(self):
        pass

    def act(self, observation, history, model_client):
        return model_client.generate(observation.rgb, prompt_for(observation.instruction))
