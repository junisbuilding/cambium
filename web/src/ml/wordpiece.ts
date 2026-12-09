export interface WordPieceToken {
  piece: string;
  id: number;
}

/**
 * Minimal, zero-dependency BERT uncased WordPiece tokenizer matching
 * `sentence-transformers/all-MiniLM-L6-v2` (vocab_size = 30522).
 */
export class BertWordPieceTokenizer {
  private vocab = new Map<string, number>();
  private idToToken: string[];
  public readonly clsId: number;
  public readonly sepId: number;
  public readonly unkId: number;
  public readonly padId: number;

  constructor(vocabList: string[]) {
    this.idToToken = vocabList;
    for (let i = 0; i < vocabList.length; i++) {
      this.vocab.set(vocabList[i], i);
    }
    this.padId = this.vocab.get('[PAD]') ?? 0;
    this.unkId = this.vocab.get('[UNK]') ?? 100;
    this.clsId = this.vocab.get('[CLS]') ?? 101;
    this.sepId = this.vocab.get('[SEP]') ?? 102;
  }

  public encodeWithTokens(text: string, maxLength = 64): WordPieceToken[] {
    const ids = this.encode(text, maxLength);
    return ids.map((id) => ({
      piece: this.idToToken[id] ?? '[UNK]',
      id,
    }));
  }

  public encode(text: string, maxLength = 64): number[] {
    const basicTokens = this.basicTokenize(text);
    const ids: number[] = [this.clsId];

    for (const token of basicTokens) {
      const pieces = this.wordpieceTokenize(token);
      for (const pid of pieces) {
        if (ids.length >= maxLength - 1) break;
        ids.push(pid);
      }
      if (ids.length >= maxLength - 1) break;
    }

    ids.push(this.sepId);
    return ids;
  }

  private basicTokenize(text: string): string[] {
    // Clean control chars, lowercase, strip combining accents (BERT do_lower_case=True)
    const normalized = text
      .normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '')
      .toLowerCase();

    const tokens: string[] = [];
    let current = '';

    for (let i = 0; i < normalized.length; i++) {
      const ch = normalized[i];
      const cp = normalized.charCodeAt(i);

      if (this.isWhitespace(cp)) {
        if (current.length > 0) {
          tokens.push(current);
          current = '';
        }
      } else if (this.isPunctuation(cp)) {
        if (current.length > 0) {
          tokens.push(current);
          current = '';
        }
        tokens.push(ch);
      } else if (cp === 0 || cp === 0xfffd || this.isControl(cp)) {
        continue;
      } else {
        current += ch;
      }
    }

    if (current.length > 0) {
      tokens.push(current);
    }
    return tokens;
  }

  private wordpieceTokenize(token: string): number[] {
    if (token.length > 100) return [this.unkId];
    const direct = this.vocab.get(token);
    if (direct !== undefined) return [direct];

    const subIds: number[] = [];
    let start = 0;
    while (start < token.length) {
      let end = token.length;
      let matchId: number | undefined;

      while (start < end) {
        let substr = token.slice(start, end);
        if (start > 0) substr = '##' + substr;
        const found = this.vocab.get(substr);
        if (found !== undefined) {
          matchId = found;
          break;
        }
        end -= 1;
      }

      if (matchId === undefined) {
        return [this.unkId];
      }
      subIds.push(matchId);
      start = end;
    }
    return subIds;
  }

  private isWhitespace(cp: number): boolean {
    return cp === 0x20 || cp === 0x09 || cp === 0x0a || cp === 0x0d || cp === 0xa0;
  }

  private isControl(cp: number): boolean {
    if (cp === 0x09 || cp === 0x0a || cp === 0x0d) return false;
    return cp < 0x20 || (cp >= 0x7f && cp <= 0x9f);
  }

  private isPunctuation(cp: number): boolean {
    if (
      (cp >= 33 && cp <= 47) ||
      (cp >= 58 && cp <= 64) ||
      (cp >= 91 && cp <= 96) ||
      (cp >= 123 && cp <= 126)
    ) {
      return true;
    }
    // Common typographic quotes/dashes
    return cp === 0x2013 || cp === 0x2014 || cp === 0x2018 || cp === 0x2019 || cp === 0x201c || cp === 0x201d || cp === 0x00b7;
  }
}
