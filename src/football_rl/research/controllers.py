"""Select a controller from the public observation at action time."""


def phase_action(observation, possession_controller, flight_controller):
    """The shooter releases inside step; the release action belongs to possession."""
    controller = flight_controller if observation[12] == 1 else possession_controller
    return controller(observation)
