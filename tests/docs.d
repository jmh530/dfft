// Run from the package root with the same arguments as tests/run.d --mir.
module check_docs;

import std.algorithm : canFind, findSplit, sort, startsWith;
import std.ascii : isAlphaNum, isWhite, toLower;
import std.file : dirEntries, exists, isFile, mkdirRecurse, readText, SpanMode, write;
import std.path : buildNormalizedPath, buildPath, dirName;
import std.process : spawnProcess, wait;
import std.regex : matchAll, regex, replaceAll;
import std.stdio : stderr, stdout, writeln;
import std.string : format, splitLines, strip;

private struct Example
{
    string location;
    string code;
    bool needsMir;
}

// GitHub fragments for the plain headings used in the guides.
private string fragment(string heading)
{
    string result;
    foreach (c; heading)
        if (isAlphaNum(c) || c == '-' || c == '_') result ~= toLower(c);
        else if (c == ' ') result ~= '-';
    return result;
}

// Replace inline code with a placeholder so a link can still use code as its label.
private string maskCode(string text)
{
    size_t start;
    string result;
    foreach (open; text.matchAll("`+"))
    {
        if (open.pre.length < start) continue;
        foreach (close; open.post.matchAll("`+"))
        {
            if (close.hit.length != open.hit.length) continue;
            result ~= text[start .. open.pre.length] ~ "x";
            start = text.length - close.post.length;
            break;
        }
    }
    return result ~ text[start .. $];
}

private bool readMarkdown(string file, string markdown, ref Example[] examples, ref bool[string] targets,
    ref string[string] links)
{
    string fence;
    size_t opening;
    bool program;
    string code;
    foreach (i, line; markdown.splitLines)
    {
        auto text = line.strip;
        size_t width;
        if (text.startsWith("```") || text.startsWith("~~~"))
            while (width < text.length && text[width] == text[0]) ++width;
        if (fence.length)
        {
            if (text.startsWith(fence) && width == text.length)
            {
                if (program)
                    examples ~= Example(format("%s:%s", file, opening), code,
                        file == buildPath("docs", "mir.md"));
                code = null;
                fence = null;
            }
            else if (program) code ~= line ~ "\n";
            continue;
        }
        if (width)
        {
            opening = i + 1;
            fence = text[0 .. width];
            auto info = text[width .. $].strip;
            program = info == "d" || (info.length > 1 && info[0] == 'd' && isWhite(info[1]));
            continue;
        }
        if (text.startsWith("#"))
        {
            auto id = file ~ "#" ~ fragment(text.strip("#").strip);
            auto unique = id;
            for (size_t n = 1; unique in targets; ++n)
                unique = format("%s-%s", id, n);
            targets[unique] = true;
        }
        // A destination may be enclosed in angle brackets and followed by a title.
        foreach (link; maskCode(text).matchAll(
            `\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\s*\)`))
        {
            auto url = link[1].length ? link[1] : link[2];
            if (url.canFind(":") || url.startsWith("//")) continue;
            auto parts = url.findSplit("#");
            auto path = parts[0].length ? buildNormalizedPath(file.dirName, parts[0]) : file;
            links[path ~ parts[1] ~ parts[2]] = format("%s:%s", file, i + 1);
        }
    }
    if (!fence.length) return true;
    stderr.writefln("%s:%s: unclosed code fence", file, opening);
    return false;
}

unittest
{
    Example[] examples;
    bool[string] targets;
    string[string] links;
    auto markdown = "~~~d\nint main() { return 1; }\n~~~~\n"
        ~ "````d\n/*\n```\n~~~\n*/\nvoid main() {}\n````\n"
        ~ "~~~text\n[ignored](missing.md)\n~~~\n";
    assert(readMarkdown("README.md", markdown, examples, targets, links));
    assert(examples.length == 2 && !links.length);
    assert(examples[0].code == "int main() { return 1; }\n" && !examples[0].needsMir);
    assert(examples[1].location == "README.md:4");
    assert(examples[1].code == "/*\n```\n~~~\n*/\nvoid main() {}\n");
    assert(readMarkdown(buildPath("docs", "mir.md"), "```d\nvoid main() {}\n```",
        examples, targets, links));
    assert(examples.length == 3 && examples[2].needsMir);
}

unittest
{
    Example[] examples;
    bool[string] targets;
    string[string] links;
    auto markdown = "`[ignored](missing.md)` [`code`](README.md \"Usage\")\n"
        ~ "``a ` [ignored](missing.md)`` [guide](#guide 'Heading')\n"
        ~ "[file](<a file.md> (Title)) [plain](other.md)";
    assert(readMarkdown("README.md", markdown, examples, targets, links));
    assert(links.length == 4);
    assert("README.md" in links && "README.md#guide" in links);
    assert("a file.md" in links && "other.md" in links);
}

private bool checkIntroduction(string path, ref string[string] links)
{
    auto ignored = regex(`<!--.*?-->|<style>.*?</style>|<script>.*?</script>`, "s");
    auto html = readText(path).replaceAll(ignored, "");
    if (!html.canFind("Development version"))
    {
        stderr.writefln("%s: missing development notice", path);
        return false;
    }

    string[string] destinations;
    foreach (link; html.matchAll(`<a\s+[^>]*?\bhref\s*=\s*["']([^"']+)["'][^>]*>([^<]+)`))
        destinations[link[2].strip] = link[1];
    foreach (label, url; [
        "Quick start": "#get-started",
        "API reference": "dfft.html",
        "v0.3.0": "changelog.html#migrating-from-v030",
        "v0.2.0": "changelog.html#migrating-from-v020",
    ])
    {
        if (destinations.get(label, "") != url)
        {
            stderr.writefln("%s: expected %s to link to %s", path, label, url);
            return false;
        }
        // Check the source headings without requiring a generated site.
        auto parts = url.findSplit("#");
        if (!parts[1].length) continue;
        auto source = parts[0].length ? "CHANGELOG.md" : "README.md";
        auto target = source ~ "#" ~ parts[2];
        if (target !in links) links[target] = path;
    }
    return true;
}

private bool checkReference(string path)
{
    auto html = readText(path);
    bool[string] ids;
    foreach (id; html.matchAll(`id="([^"]+)"`)) ids[id[1]] = true;
    foreach (link; html.matchAll(`href="#([^"]+)"`))
        if (link[1] !in ids)
        {
            stderr.writefln("%s: missing anchor #%s", path, link[1]);
            return false;
        }
    return true;
}

int main(string[] args)
{
    if (args.length < 4)
    {
        stderr.writeln("Pass the mir-algorithm and mir-core source directories and at least one compiler.");
        return 1;
    }
    string[] files = ["README.md", "CONTRIBUTING.md", "CHANGELOG.md", buildPath("site", "README.md")];
    foreach (entry; dirEntries("docs", "*.md", SpanMode.depth))
        if (entry.isFile) files ~= entry.name;
    sort(files);
    Example[] examples;
    bool[string] targets;
    string[string] links;
    foreach (file; files)
        if (!readMarkdown(file, readText(file), examples, targets, links)) return 1;
    if (!checkIntroduction(buildPath("site", "intro.html"), links)) return 1;
    foreach (target, location; links)
        if (target.canFind('#') ? target !in targets : (!exists(target) || !isFile(target)))
        {
            stderr.writefln("%s: broken link to %s", location, target);
            return 1;
        }
    if (!examples.length)
    {
        stderr.writeln("No D examples found in Markdown.");
        return 1;
    }

    auto output = buildPath("build", "docs");
    mkdirRecurse(output);
    auto path = buildPath("build", "doc_example.d");
    foreach (dc; args[3 .. $])
    {
        auto flags = [dc, "-Isource"];
        auto mir = ["-I" ~ args[1], "-I" ~ args[2]];
        auto modules = ["package", "backend", "mir"];
        auto command = flags ~ mir ~ ["-w", "-D", "-Dd" ~ output, "-o-"];
        foreach (name; modules) command ~= "source/dfft/" ~ name ~ ".d";
        if (wait(spawnProcess(command))) return 1;
        foreach (name; modules)
            if (!checkReference(buildPath(output, name ~ ".html"))) return 1;

        flags ~= ["-i", "-preview=dip1000"];
        version (Windows) mir ~= "-L/IMPLIB:build/doc_example.lib";
        foreach (example; examples)
        {
            writeln(dc, " running ", example.location);
            stdout.flush();
            write(path, example.code);
            auto exampleFlags = example.needsMir ? flags ~ mir : flags;
            if (wait(spawnProcess(exampleFlags ~ ["-run", path]))) return 1;
        }
        writeln(dc, " passed Ddoc checks and ", examples.length, " Markdown examples.");
    }
    return 0;
}
