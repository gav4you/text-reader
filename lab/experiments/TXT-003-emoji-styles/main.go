// Counts what read.py wrote down in answers.json: for each drawing style, how many emojis were named right. It fails if
// the table in README.md says something else, if a planted mistake doesn't change the count, or if the new emoji reader
// names more than one in a hundred fewer than the one before in any style. mixed.go does the same for text taken for emojis
// and the other way round, and fails if the new one takes more text for emojis on clean pages, or reads clearly less of it right.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

type style struct {
	Want    string
	Readers map[string]struct{ Got string }
}

// The styles in the order of the table. The emoji reader learned from the drawings of the taught ones.
var styles = []struct {
	file, name string
	taught     bool
}{
	{"noto", "Noto (Google, older Android)", true},
	{"fluent", "Fluent, 3D (Microsoft)", true},
	{"fluent-flat", "Fluent, flat (Microsoft)", true},
	{"twemoji", "Twemoji (X, Discord)", true},
	{"noto-outline", "Noto Emoji, black outlines (Google)", true},
	{"samsung", "Samsung", false},
	{"apple", "Apple", false},
	{"whatsapp", "WhatsApp", false},
	{"facebook", "Facebook", false},
	{"messenger", "Messenger", false},
	{"toss", "Toss Face", false},
	{"openmoji", "OpenMoji", false},
	{"android", "Noto 3D (Google, newest Android), never tested before", false},
	{"mona", "Mona, never tested before", false},
}

var kinds = []string{"before, clean", "new, clean", "before, blurred", "new, blurred"}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run() error {
	data, err := os.ReadFile("answers.json")
	if err != nil {
		return err
	}
	var answers map[string]style
	if err := json.Unmarshal(data, &answers); err != nil {
		return err
	}
	page, err := os.ReadFile("README.md")
	if err != nil {
		return err
	}
	var problems []string
	wrong := func(format string, args ...any) { problems = append(problems, fmt.Sprintf(format, args...)) }
	if len(answers) != len(styles) {
		wrong("%d styles in answers.json, not %d", len(answers), len(styles))
	}
	planted, noticed := 0, 0
	for _, s := range styles {
		want := []rune(answers[s.file].Want)
		row := fmt.Sprintf("| %s | %s | %d |", s.name, map[bool]string{true: "Yes", false: "No"}[s.taught], len(want))
		count := map[string]int{}
		for _, kind := range kinds {
			got := []rune(answers[s.file].Readers[kind].Got)
			if len(got) != len(want) || len(want) == 0 {
				return fmt.Errorf("%s, %s: %d answers for %d emojis", s.file, kind, len(got), len(want))
			}
			n := right(want, got)
			count[kind] = n
			row += fmt.Sprintf(" %.1f%% |", 100*float64(n)/float64(len(want)))

			// A mistake in one emoji that was right has to cost exactly one, and the answers moved on by one emoji nearly all.
			for i := range got {
				if got[i] == want[i] {
					was := got[i]
					got[i] = want[(i+1)%len(want)]
					planted++
					if right(want, got) == n-1 {
						noticed++
					}
					got[i] = was
				}
			}
			if moved := right(want, append(got[1:len(got):len(got)], got[0])); moved*50 > len(want) {
				wrong("%s, %s: %d of %d are still right with the answers moved by one", s.file, kind, moved, len(want))
			}
		}
		fmt.Println(row)
		if !strings.Contains(string(page), row) {
			wrong("README.md doesn't have this row: %s", row)
		}
		for _, k := range []string{"clean", "blurred"} {
			now, was := count["new, "+k], count["before, "+k]
			if now < was {
				fmt.Printf("  Worse: %s, %s, %d right with the new one, %d with the one before\n", s.name, k, now, was)
			}
			if (was-now)*100 > len(want) {
				wrong("%s, %s: the new one names more than one in a hundred fewer", s.file, k)
			}
		}
	}
	fmt.Printf("%d of %d planted mistakes noticed\n", noticed, planted)
	if noticed != planted {
		wrong("the count missed %d planted mistakes", planted-noticed)
	}
	for _, file := range []string{"mixed.json", "again.json"} {
		more, err := mixUps(string(page), file)
		if err != nil {
			return err
		}
		problems = append(problems, more...)
	}
	if problems != nil {
		return fmt.Errorf("%s", strings.Join(problems, "\n"))
	}
	return nil
}

func right(want, got []rune) int {
	n := 0
	for i := range want {
		if want[i] == got[i] {
			n++
		}
	}
	return n
}
