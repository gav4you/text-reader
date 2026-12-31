// Counts the mix-ups between text and emojis in mixed.json and again.json, both ways, and what became of everything else.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
	"strings"
)

// What was in the picture (its kind and the text itself), and what the reader read there.
type thing [3]string

// The styles of the pages with look-alikes.
var alike = []struct {
	file, name string
	taught     bool
}{
	{"alike-twemoji", "Twemoji", true},
	{"alike-noto", "Noto", true},
	{"alike-noto-outline", "Noto Emoji, black outlines", true},
	{"alike-apple", "Apple", false},
	{"alike-toss", "Toss Face", false},
	{"alike-openmoji", "OpenMoji", false},
}

func mixUps(page, file string) ([]string, error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	var answers map[string]struct{ Readers map[string][]thing }
	if err := json.Unmarshal(data, &answers); err != nil {
		return nil, err
	}
	names, err := os.ReadFile("../../../emojireader/emojis.txt")
	if err != nil {
		return nil, err
	}
	set := map[rune]bool{}
	for _, r := range string(names) {
		set[r] = r != '\n'
	}
	known := func(r rune) bool { return set[r] }
	var problems []string
	if len(answers) != len(alike) {
		problems = append(problems, fmt.Sprintf("%d styles in %s, not %d", len(answers), file, len(alike)))
	}
	planted, noticed := 0, 0
	total, became := map[string]int{}, map[string]int{}
	fmt.Println(file)
	for _, s := range alike {
		for _, way := range ways {
			all := len(only(answers[s.file].Readers[kinds[0]], way))
			row := fmt.Sprintf("| %s | %s | %s | %d |", s.name, map[bool]string{true: "Yes", false: "No"}[s.taught], way, all)
			for _, kind := range kinds {
				things := only(answers[s.file].Readers[kind], way)
				if len(things) != all || all == 0 {
					return nil, fmt.Errorf("%s, %s, %s: %d things, not %d", s.file, kind, way, len(things), all)
				}
				n := mixedUp(things, known)
				total[kind+way] += n
				for _, x := range things {
					became[kind+way+outcome(x, known)]++
				}
				row += fmt.Sprintf(" %d |", n)

				// Reading a thing as the other kind has to count as one more mix-up.
				for k := range things {
					if mixedUp(things[k:k+1], known) == 1 {
						continue
					}
					was := things[k][2]
					things[k][2] = map[string]string{ways[0]: "😀", ways[1]: "abc", ways[2]: "o"}[way]
					planted++
					if mixedUp(things[k:k+1], known) == 1 {
						noticed++
					}
					things[k][2] = was
				}
			}
			if file != "mixed.json" {
				continue // only the first reading is listed for each style
			}
			fmt.Println(row)
			if !strings.Contains(page, row) {
				problems = append(problems, "README.md doesn't have this row: "+row)
			}
		}
	}
	fmt.Printf("%d of %d planted mix-ups noticed\n", noticed, planted)
	if noticed != planted {
		problems = append(problems, fmt.Sprintf("the count missed %d planted mix-ups", planted-noticed))
	}
	for i, way := range ways {
		for _, o := range outcomes {
			row, some := fmt.Sprintf("| %s | %s |", []string{"Text", "Emoji", "Icon"}[i], o), 0
			for _, kind := range kinds {
				some += became[kind+way+o]
				row += fmt.Sprintf(" %d |", became[kind+way+o])
			}
			if some == 0 {
				continue
			}
			fmt.Println(row)
			if !strings.Contains(page, row) {
				problems = append(problems, "README.md doesn't have this row: "+row)
			}
		}
		for _, k := range []string{"clean", "blurred"} {
			if now, was := became["new, "+k+way+"right"], became["before, "+k+way+"right"]; i == 0 && (was-now)*200 > was {
				problems = append(problems, fmt.Sprintf("%s, %s: %d texts right, %d before", file, k, now, was))
			}
			now, was := total["new, "+k+way], total["before, "+k+way]
			fmt.Printf("%s, %s, all six styles: %d before, %d now\n", way, k, was, now)
			if now > was && k == "clean" && way == ways[0] {
				problems = append(problems, fmt.Sprintf("%s, %s: %d for the new one, %d for the one before", way, k, now, was))
			}
		}
	}
	return problems, nil
}

// The mix-ups that are counted.
var ways = []string{"Text taken for an emoji", "Emoji taken for text", "Icon taken for either"}

// What can become of a thing. For an icon, right means that nothing was read there.
var outcomes = []string{"right", "taken for an emoji", "taken for text", "another emoji", "read wrong", "not read"}

func outcome(x thing, known func(rune) bool) string {
	read, way := strings.TrimSpace(x[2]), wayOf(x)
	emoji := strings.ContainsFunc(read, known)
	switch {
	case way == ways[2] && read == "", way == ways[1] && strings.Contains(read, x[1]),
		way == ways[0] && slices.Contains(strings.FieldsFunc(read, func(r rune) bool { return r == ' ' || known(r) }), x[1]):
		return "right"
	case read == "":
		return "not read"
	case way == ways[1] && emoji:
		return "another emoji"
	case emoji:
		return "taken for an emoji"
	case way == ways[0]:
		return "read wrong"
	}
	return "taken for text"
}

func wayOf(x thing) string {
	switch {
	case x[0] == "icon":
		return ways[2]
	case strings.Contains(x[0], "emoji"):
		return ways[1]
	}
	return ways[0]
}

func only(things []thing, way string) (out []thing) {
	for _, x := range things {
		if wayOf(x) == way {
			out = append(out, x)
		}
	}
	return
}

func mixedUp(things []thing, known func(rune) bool) int {
	n := 0
	for _, x := range things {
		read := strings.TrimSpace(x[2])
		emoji, itself := strings.ContainsFunc(read, known), slices.Contains(strings.FieldsFunc(read, func(r rune) bool { return r == ' ' || known(r) }), x[1])
		switch wayOf(x) {
		case ways[0]:
			if emoji && !itself {
				n++
			}
		case ways[1]:
			if read != "" && !emoji {
				n++
			}
		case ways[2]:
			if read != "" {
				n++
			}
		}
	}
	return n
}
