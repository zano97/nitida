// A slow computer makes the tests slower, not red: what a test waits for may take this long to appear
// (one second by default, too little for the computers of GitHub on a bad day).
import { configure } from "@testing-library/react";

configure({ asyncUtilTimeout: 10_000 });
