"""Message preparation helpers of the feature step: epochs, detection count, index column, candids."""


def gather_epochs(messages: list, survey) -> list:
    """Return shallow copies of the messages with the survey epochs under "detections"."""
    gathered = []  # copies of the messages with their epochs gathered
    for message in messages:  # every incoming message
        copied = message.copy()  # shallow copy, the input message keeps its own keys
        copied["detections"] = survey.epochs_from_message(message)  # epochs the survey keeps
        gathered.append(copied)  # candidate for the count filter
    return gathered  # same order as the input


def has_enough_detections(message: dict, minimum: int) -> bool:
    """Return whether the message has at least `minimum` non-forced epochs."""
    n_dets = len([True for det in message["detections"] if not det.get("forced", False)])  # non-forced epochs
    return n_dets >= minimum  # enough to compute features


def with_index_column(epochs: list, id_column: str) -> list:
    """Return new epoch dicts with index_column set to "<detection id>_<oid>"."""
    return [  # one new dict per epoch
        {**x, "index_column": str(x[id_column]) + "_" + str(x["oid"])}  # "<detection id>_<oid>"
        for x in epochs  # every epoch, input dicts untouched
    ]  # end of the list


def collect_candids(messages: list, id_column: str) -> dict:
    """Return oid -> detection ids of all its messages, concatenated in message order."""
    candids = {}  # oid -> detection ids of its messages
    for message in messages:  # every prepared message
        if not message["oid"] in candids:  # first message of this oid
            candids[message["oid"]] = []  # start its list
        candids[message["oid"]].extend(message[id_column])  # detection ids of this message
    return candids  # same dict of lists the step passed to the survey before
