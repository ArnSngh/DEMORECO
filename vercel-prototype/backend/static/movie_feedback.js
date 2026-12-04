export const MOVIE_FEEDBACK_ACTIONS = Object.freeze([
    Object.freeze({
        action: "like",
        value: 1,
        label: "Like",
        activeLabel: "Liked",
    }),
    Object.freeze({
        action: "dislike",
        value: -1,
        label: "Dislike",
        activeLabel: "Disliked",
    }),
    Object.freeze({
        action: "not_interested",
        value: -2,
        label: "Not interested",
        activeLabel: "Not interested",
    }),
]);

export function getMovieFeedbackAction(preference) {
    return (
        MOVIE_FEEDBACK_ACTIONS.find(
            (action) => action.value === preference,
        ) || null
    );
}

export function getMovieFeedbackValue(actionName) {
    const action = MOVIE_FEEDBACK_ACTIONS.find(
        (item) => item.action === actionName,
    );
    if (!action) {
        throw new RangeError("Unknown movie feedback action.");
    }
    return action.value;
}
