import assert from "node:assert/strict";
import test from "node:test";

import {
    getMovieFeedbackAction,
    getMovieFeedbackValue,
    MOVIE_FEEDBACK_ACTIONS,
} from "../static/movie_feedback.js";

test("movie feedback actions map to persisted preference values", () => {
    assert.deepEqual(
        MOVIE_FEEDBACK_ACTIONS.map(({ action, value }) => [action, value]),
        [
            ["like", 1],
            ["dislike", -1],
            ["not_interested", -2],
        ],
    );
});

test("saved feedback state maps back to its active button label", () => {
    assert.equal(getMovieFeedbackAction(1).activeLabel, "Liked");
    assert.equal(getMovieFeedbackAction(-1).activeLabel, "Disliked");
    assert.equal(getMovieFeedbackAction(-2).activeLabel, "Not interested");
    assert.equal(getMovieFeedbackAction(null), null);
});

test("unknown feedback actions are rejected", () => {
    assert.throws(
        () => getMovieFeedbackValue("skip_everything"),
        RangeError,
    );
});
