import { CODAMA_ERROR__RENDERERS__UNSUPPORTED_NODE, CodamaError } from '@codama/errors';
import { isNode, REGISTERED_TYPE_NODE_KINDS } from '@codama/nodes';
import { extendVisitor, pipe, staticVisitor, visit } from '@codama/visitors-core';

import type { ParsedInstructionArgument } from '../fragments';
import { addFragmentImports, Fragment, fragment, mergeFragments } from '../utils';

export type InstructionArgumentAssignmentOptions = {
    bufferName: string;
    useVecBuffer: boolean;
    /** When true, write by extending the buffer instead of writing at offset (for Vec element serialization). */
    appendOnly?: boolean;
};

const DEFAULT_ASSIGNMENT_OPTIONS: InstructionArgumentAssignmentOptions = {
    bufferName: 'uninit_data',
    useVecBuffer: false,
};

type ArgumentWithValueExpression = ParsedInstructionArgument & { valueExpression?: Fragment };
type AssignmentVisitorResult = [Fragment, number];

function getValueExpr(argument: ArgumentWithValueExpression): Fragment {
    return (argument as ArgumentWithValueExpression).valueExpression ?? fragment`self.${argument.displayName}`;
}

export function getInstructionArgumentAssignmentVisitor(
    argument: ArgumentWithValueExpression,
    offset: number,
    options: InstructionArgumentAssignmentOptions = DEFAULT_ASSIGNMENT_OPTIONS,
) {
    const { bufferName, useVecBuffer, appendOnly = false } = options;
    const valueExpr = getValueExpr(argument);

    return pipe(
        staticVisitor((): AssignmentVisitorResult => [fragment``, 0], {
            keys: [...REGISTERED_TYPE_NODE_KINDS, 'definedTypeLinkNode'],
        }),
        v =>
            extendVisitor(v, {
                visitArrayType(arrayType): AssignmentVisitorResult {
                    // Fixed-size array [T; N]: write each element at successive offsets
                    if (isNode(arrayType.count, 'fixedCountNode')) {
                        const n = arrayType.count.value;
                        const elementSize = argument.fixedSize !== null ? argument.fixedSize / n : 0;
                        const fragments: Fragment[] = [];
                        let currentOffset = offset;
                        for (let i = 0; i < n; i++) {
                            const elemArg: ArgumentWithValueExpression = {
                                ...argument,
                                valueExpression: fragment`self.${argument.displayName}[${i}]`,
                                fixedSize: elementSize,
                            };
                            const [frag, nextOffset] = visit(
                                arrayType.item,
                                getInstructionArgumentAssignmentVisitor(elemArg, currentOffset, options),
                            );
                            fragments.push(frag);
                            currentOffset = nextOffset;
                        }
                        return [mergeFragments(fragments, cs => cs.join('\n')), currentOffset];
                    }

                    // Variable-length array (Vec): only supported when building a Vec buffer
                    if (!useVecBuffer) {
                        return [fragment``, offset];
                    }

                    // Field is &'a Vec<T>, so use self.x (not &self.x) for .len() and iteration
                    const vecExpr = fragment`self.${argument.displayName}`;

                    // Remainder: rest of data. For Vec<u8> extend slice; otherwise extend each element.
                    if (isNode(arrayType.count, 'remainderCountNode')) {
                        if (isNode(arrayType.item, 'numberTypeNode') && arrayType.item.format === 'u8') {
                            return [
                                addFragmentImports(
                                    fragment`${bufferName}.extend_from_slice(${vecExpr});`,
                                    [],
                                ),
                                offset,
                            ];
                        }
                        // For other item types, extend each element
                        const elemArg: ArgumentWithValueExpression = {
                            ...argument,
                            valueExpression: fragment`item`,
                            fixedSize: null,
                        };
                        const [elemFrag]: AssignmentVisitorResult = visit(
                            arrayType.item,
                            getInstructionArgumentAssignmentVisitor(elemArg, offset, {
                                ...options,
                                appendOnly: true,
                            }),
                        );
                        return [
                            addFragmentImports(
                                fragment`for item in ${vecExpr} {\n${elemFrag}\n}`,
                                [],
                            ),
                            offset,
                        ];
                    }

                    // Prefixed: length (e.g. u32) then each item
                    if (isNode(arrayType.count, 'prefixedCountNode')) {
                        const prefixType = (arrayType.count as { prefix?: { format?: string } }).prefix;
                        const prefixFormat = prefixType?.format ?? 'u32';
                        const lenExpr = fragment`(${vecExpr}.len() as ${prefixFormat})`;
                        const lenFrag = addFragmentImports(
                            fragment`${bufferName}.extend_from_slice(&${lenExpr}.to_le_bytes());`,
                            [],
                        );
                        const elemArg: ArgumentWithValueExpression = {
                            ...argument,
                            valueExpression: fragment`item`,
                            fixedSize: null,
                        };
                        const [elemFrag]: AssignmentVisitorResult = visit(
                            arrayType.item,
                            getInstructionArgumentAssignmentVisitor(elemArg, offset, {
                                ...options,
                                appendOnly: true,
                            }),
                        );
                        return [
                            mergeFragments(
                                [
                                    lenFrag,
                                    addFragmentImports(
                                        fragment`for item in ${vecExpr} {\n${elemFrag}\n}`,
                                        [],
                                    ),
                                ],
                                cs => cs.join('\n'),
                            ),
                            offset,
                        ];
                    }

                    return [fragment``, offset];
                },

                visitBooleanType() {
                    return [fragment``, 0];
                },

                visitBytesType() {
                    return [fragment``, 0];
                },

                visitDefinedTypeLink() {
                    return [fragment``, 0];
                },

                visitEnumEmptyVariantType() {
                    return [fragment``, 0];
                },

                visitEnumStructVariantType() {
                    return [fragment``, 0];
                },

                visitEnumTupleVariantType() {
                    return [fragment``, 0];
                },

                visitEnumType() {
                    return [fragment``, 0];
                },

                visitFixedSizeType(fixedSizeType, { self }) {
                    if (isNode(fixedSizeType.type, 'stringTypeNode')) {
                        const value =
                            argument.defaultValue ?
                                fragment`&${argument.resolvedDefaultValue}`
                            :   fragment`${valueExpr}.as_ref()`;
                        if (appendOnly) {
                            return [
                                addFragmentImports(
                                    fragment`${bufferName}.extend_from_slice(${value}.as_bytes());`,
                                    [],
                                ),
                                offset,
                            ];
                        }
                        if (useVecBuffer) {
                            return [
                                mergeFragments(
                                    [
                                        addFragmentImports(
                                            fragment`${bufferName}.resize(${offset} + ${argument.fixedSize!}, 0);`,
                                            [],
                                        ),
                                        fragment`${bufferName}[${offset}..].copy_from_slice(${value}.as_bytes());`,
                                    ],
                                    cs => cs.join('\n'),
                                ),
                                offset + argument.fixedSize!,
                            ];
                        }
                        return [
                            addFragmentImports(
                                fragment`write_bytes(&mut ${bufferName}[${offset}..${offset + argument.fixedSize!}], ${value});`,
                                ['super::write_bytes'],
                            ),
                            offset + argument.fixedSize!,
                        ];
                    }

                    return visit(fixedSizeType.type, self);
                },

                visitMapType() {
                    return [fragment``, 0];
                },

                visitNumberType(numberType) {
                    // Add type suffix for literal numbers (e.g. 8u32) so .to_le_bytes() is valid in Rust
                    const value =
                        argument.defaultValue ?
                            fragment`${argument.resolvedDefaultValue}${numberType.format}`
                        :   valueExpr;
                    if (appendOnly) {
                        if (numberType.format === 'u8') {
                            return [
                                addFragmentImports(
                                    fragment`${bufferName}.extend_from_slice(&[${value}]);`,
                                    [],
                                ),
                                offset,
                            ];
                        }
                        return [
                            addFragmentImports(
                                fragment`${bufferName}.extend_from_slice(&${value}.to_le_bytes());`,
                                [],
                            ),
                            offset,
                        ];
                    }
                    if (numberType.format === 'u8') {
                    if (useVecBuffer) {
                        return [
                            mergeFragments(
                                [
                                    addFragmentImports(
                                        fragment`${bufferName}.resize(${offset} + 1, 0);`,
                                        [],
                                    ),
                                    fragment`${bufferName}[${offset}] = ${value};`,
                                ],
                                cs => cs.join('\n'),
                            ),
                            offset + 1,
                        ];
                    }
                    return [fragment`${bufferName}[${offset}] = ${value};`, offset + 1];
                }
                if (useVecBuffer) {
                    return [
                        mergeFragments(
                            [
                                addFragmentImports(
                                    fragment`${bufferName}.resize(${offset} + ${argument.fixedSize!}, 0);`,
                                    [],
                                ),
                                fragment`${bufferName}[${offset}..].copy_from_slice(&${value}.to_le_bytes());`,
                            ],
                            cs => cs.join('\n'),
                        ),
                        offset + argument.fixedSize!,
                    ];
                }
                return [
                    addFragmentImports(
                        fragment`write_bytes(&mut ${bufferName}[${offset}..${offset + argument.fixedSize!}], &${value}.to_le_bytes());`,
                        ['super::write_bytes'],
                    ),
                    offset + argument.fixedSize!,
                ];
                },

                visitOptionType() {
                    return [fragment``, 0];
                },

                visitPublicKeyType() {
                    const value =
                        argument.defaultValue ?
                            fragment`${argument.resolvedDefaultValue}`
                        :   valueExpr;
                    if (appendOnly) {
                        return [
                            addFragmentImports(
                                fragment`${bufferName}.extend_from_slice(${value}.as_ref());`,
                                [],
                            ),
                            offset,
                        ];
                    }
                    if (useVecBuffer) {
                        return [
                            mergeFragments(
                                [
                                    addFragmentImports(
                                        fragment`${bufferName}.resize(${offset} + ${argument.fixedSize!}, 0);`,
                                        [],
                                    ),
                                    fragment`${bufferName}[${offset}..].copy_from_slice(${value}.as_ref());`,
                                ],
                                cs => cs.join('\n'),
                            ),
                            offset + argument.fixedSize!,
                        ];
                    }
                    return [
                        addFragmentImports(
                            fragment`write_bytes(&mut ${bufferName}[${offset}..${offset + argument.fixedSize!}], ${value}.as_ref());`,
                            ['super::write_bytes'],
                        ),
                        offset + argument.fixedSize!,
                    ];
                },

                visitRemainderOptionType(node) {
                    throw new CodamaError(CODAMA_ERROR__RENDERERS__UNSUPPORTED_NODE, { kind: node.kind, node });
                },

                visitSetType() {
                    return [fragment``, 0];
                },

                visitSizePrefixType() {
                    return [fragment``, 0];
                },

                visitStringType() {
                    return [fragment``, 0];
                },

                visitStructFieldType() {
                    return [fragment``, 0];
                },

                visitStructType() {
                    return [fragment``, 0];
                },

                visitTupleType() {
                    return [fragment``, 0];
                },

                visitZeroableOptionType(node) {
                    throw new CodamaError(CODAMA_ERROR__RENDERERS__UNSUPPORTED_NODE, { kind: node.kind, node });
                },
            }),
    );
}
